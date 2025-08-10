import {
  mergeCapabilities,
  Protocol,
  ProtocolOptions,
  RequestOptions,
} from "../shared/protocol.js";
import { Transport } from "../shared/transport.js";
import {
  CallToolRequest,
  CallToolResultSchema,
  CallToolResult,
  ClientCapabilities,
  ClientNotification,
  ClientRequest,
  ClientResult,
  CompatibilityCallToolResultSchema,
  CompleteRequest,
  CompleteResultSchema,
  EmptyResultSchema,
  GetPromptRequest,
  GetPromptResultSchema,
  Implementation,
  InitializeResultSchema,
  LATEST_PROTOCOL_VERSION,
  ListPromptsRequest,
  ListPromptsResultSchema,
  ListResourcesRequest,
  ListResourcesResultSchema,
  ListResourceTemplatesRequest,
  ListResourceTemplatesResultSchema,
  ListToolsRequest,
  ListToolsResultSchema,
  LoggingLevel,
  Notification,
  ReadResourceRequest,
  ReadResourceResultSchema,
  Request,
  Result,
  ServerCapabilities,
  SubscribeRequest,
  SUPPORTED_PROTOCOL_VERSIONS,
  UnsubscribeRequest,
  Tool,
  ErrorCode,
  McpError,
  ChainContent,
} from "../types.js";
import Ajv from "ajv";
import type { ValidateFunction } from "ajv";

export type ClientOptions = ProtocolOptions & {
  /**
   * Capabilities to advertise as being supported by this client.
   */
  capabilities?: ClientCapabilities;
};

/**
 * An MCP client on top of a pluggable transport.
 *
 * The client will automatically begin the initialization flow with the server when connect() is called.
 *
 * To use with custom types, extend the base Request/Notification/Result types and pass them as type parameters:
 *
 * ```typescript
 * // Custom schemas
 * const CustomRequestSchema = RequestSchema.extend({...})
 * const CustomNotificationSchema = NotificationSchema.extend({...})
 * const CustomResultSchema = ResultSchema.extend({...})
 *
 * // Type aliases
 * type CustomRequest = z.infer<typeof CustomRequestSchema>
 * type CustomNotification = z.infer<typeof CustomNotificationSchema>
 * type CustomResult = z.infer<typeof CustomResultSchema>
 *
 * // Create typed client
 * const client = new Client<CustomRequest, CustomNotification, CustomResult>({
 *   name: "CustomClient",
 *   version: "1.0.0"
 * })
 * ```
 */
export class Client<
  RequestT extends Request = Request,
  NotificationT extends Notification = Notification,
  ResultT extends Result = Result,
> extends Protocol<
  ClientRequest | RequestT,
  ClientNotification | NotificationT,
  ClientResult | ResultT
> {
  private _serverCapabilities?: ServerCapabilities;
  private _serverVersion?: Implementation;
  private _capabilities: ClientCapabilities;
  private _instructions?: string;
  private _cachedToolOutputValidators: Map<string, ValidateFunction> = new Map();
  private _cachedToolInputValidators: Map<string, ValidateFunction> = new Map();
  private _cachedTools: Map<string, Tool> = new Map();
  private _ajv: InstanceType<typeof Ajv>;

  /**
   * Initializes this client with the given name and version information.
   */
  constructor(
    private _clientInfo: Implementation,
    options?: ClientOptions,
  ) {
    super(options);
    this._capabilities = options?.capabilities ?? {};
    this._ajv = new Ajv();
  }

  /**
   * Registers new capabilities. This can only be called before connecting to a transport.
   *
   * The new capabilities will be merged with any existing capabilities previously given (e.g., at initialization).
   */
  public registerCapabilities(capabilities: ClientCapabilities): void {
    if (this.transport) {
      throw new Error(
        "Cannot register capabilities after connecting to transport",
      );
    }

    this._capabilities = mergeCapabilities(this._capabilities, capabilities);
  }

  protected assertCapability(
    capability: keyof ServerCapabilities,
    method: string,
  ): void {
    if (!this._serverCapabilities?.[capability]) {
      throw new Error(
        `Server does not support ${capability} (required for ${method})`,
      );
    }
  }

  override async connect(transport: Transport, options?: RequestOptions): Promise<void> {
    await super.connect(transport);
    // When transport sessionId is already set this means we are trying to reconnect.
    // In this case we don't need to initialize again.
    if (transport.sessionId !== undefined) {
      return;
    }
    try {
      const result = await this.request(
        {
          method: "initialize",
          params: {
            protocolVersion: LATEST_PROTOCOL_VERSION,
            capabilities: this._capabilities,
            clientInfo: this._clientInfo,
          },
        },
        InitializeResultSchema,
        options
      );

      if (result === undefined) {
        throw new Error(`Server sent invalid initialize result: ${result}`);
      }

      if (!SUPPORTED_PROTOCOL_VERSIONS.includes(result.protocolVersion)) {
        throw new Error(
          `Server's protocol version is not supported: ${result.protocolVersion}`,
        );
      }

      this._serverCapabilities = result.capabilities;
      this._serverVersion = result.serverInfo;
      // HTTP transports must set the protocol version in each header after initialization.
      if (transport.setProtocolVersion) {
        transport.setProtocolVersion(result.protocolVersion);
      }

      this._instructions = result.instructions;

      await this.notification({
        method: "notifications/initialized",
      });
    } catch (error) {
      // Disconnect if initialization fails.
      void this.close();
      throw error;
    }
  }

  /**
   * After initialization has completed, this will be populated with the server's reported capabilities.
   */
  getServerCapabilities(): ServerCapabilities | undefined {
    return this._serverCapabilities;
  }

  /**
   * After initialization has completed, this will be populated with information about the server's name and version.
   */
  getServerVersion(): Implementation | undefined {
    return this._serverVersion;
  }

  /**
   * After initialization has completed, this may be populated with information about the server's instructions.
   */
  getInstructions(): string | undefined {
    return this._instructions;
  }

  protected assertCapabilityForMethod(method: RequestT["method"]): void {
    switch (method as ClientRequest["method"]) {
      case "logging/setLevel":
        if (!this._serverCapabilities?.logging) {
          throw new Error(
            `Server does not support logging (required for ${method})`,
          );
        }
        break;

      case "prompts/get":
      case "prompts/list":
        if (!this._serverCapabilities?.prompts) {
          throw new Error(
            `Server does not support prompts (required for ${method})`,
          );
        }
        break;

      case "resources/list":
      case "resources/templates/list":
      case "resources/read":
      case "resources/subscribe":
      case "resources/unsubscribe":
        if (!this._serverCapabilities?.resources) {
          throw new Error(
            `Server does not support resources (required for ${method})`,
          );
        }

        if (
          method === "resources/subscribe" &&
          !this._serverCapabilities.resources.subscribe
        ) {
          throw new Error(
            `Server does not support resource subscriptions (required for ${method})`,
          );
        }

        break;

      case "tools/call":
      case "tools/list":
        if (!this._serverCapabilities?.tools) {
          throw new Error(
            `Server does not support tools (required for ${method})`,
          );
        }
        break;

      case "completion/complete":
        if (!this._serverCapabilities?.completions) {
          throw new Error(
            `Server does not support completions (required for ${method})`,
          );
        }
        break;

      case "initialize":
        // No specific capability required for initialize
        break;

      case "ping":
        // No specific capability required for ping
        break;
    }
  }

  protected assertNotificationCapability(
    method: NotificationT["method"],
  ): void {
    switch (method as ClientNotification["method"]) {
      case "notifications/roots/list_changed":
        if (!this._capabilities.roots?.listChanged) {
          throw new Error(
            `Client does not support roots list changed notifications (required for ${method})`,
          );
        }
        break;

      case "notifications/initialized":
        // No specific capability required for initialized
        break;

      case "notifications/cancelled":
        // Cancellation notifications are always allowed
        break;

      case "notifications/progress":
        // Progress notifications are always allowed
        break;
    }
  }

  protected assertRequestHandlerCapability(method: string): void {
    switch (method) {
      case "sampling/createMessage":
        if (!this._capabilities.sampling) {
          throw new Error(
            `Client does not support sampling capability (required for ${method})`,
          );
        }
        break;

      case "elicitation/create":
        if (!this._capabilities.elicitation) {
          throw new Error(
            `Client does not support elicitation capability (required for ${method})`,
          );
        }
        break;

      case "roots/list":
        if (!this._capabilities.roots) {
          throw new Error(
            `Client does not support roots capability (required for ${method})`,
          );
        }
        break;

      case "ping":
        // No specific capability required for ping
        break;
    }
  }

  async ping(options?: RequestOptions) {
    return this.request({ method: "ping" }, EmptyResultSchema, options);
  }

  async complete(params: CompleteRequest["params"], options?: RequestOptions) {
    return this.request(
      { method: "completion/complete", params },
      CompleteResultSchema,
      options,
    );
  }

  async setLoggingLevel(level: LoggingLevel, options?: RequestOptions) {
    return this.request(
      { method: "logging/setLevel", params: { level } },
      EmptyResultSchema,
      options,
    );
  }

  async getPrompt(
    params: GetPromptRequest["params"],
    options?: RequestOptions,
  ) {
    return this.request(
      { method: "prompts/get", params },
      GetPromptResultSchema,
      options,
    );
  }

  async listPrompts(
    params?: ListPromptsRequest["params"],
    options?: RequestOptions,
  ) {
    return this.request(
      { method: "prompts/list", params },
      ListPromptsResultSchema,
      options,
    );
  }

  async listResources(
    params?: ListResourcesRequest["params"],
    options?: RequestOptions,
  ) {
    return this.request(
      { method: "resources/list", params },
      ListResourcesResultSchema,
      options,
    );
  }

  async listResourceTemplates(
    params?: ListResourceTemplatesRequest["params"],
    options?: RequestOptions,
  ) {
    return this.request(
      { method: "resources/templates/list", params },
      ListResourceTemplatesResultSchema,
      options,
    );
  }

  async readResource(
    params: ReadResourceRequest["params"],
    options?: RequestOptions,
  ) {
    return this.request(
      { method: "resources/read", params },
      ReadResourceResultSchema,
      options,
    );
  }

  async subscribeResource(
    params: SubscribeRequest["params"],
    options?: RequestOptions,
  ) {
    return this.request(
      { method: "resources/subscribe", params },
      EmptyResultSchema,
      options,
    );
  }

  async unsubscribeResource(
    params: UnsubscribeRequest["params"],
    options?: RequestOptions,
  ) {
    return this.request(
      { method: "resources/unsubscribe", params },
      EmptyResultSchema,
      options,
    );
  }

  async callTool(
    params: CallToolRequest["params"],
    resultSchema:
      | typeof CallToolResultSchema
      | typeof CompatibilityCallToolResultSchema = CallToolResultSchema,
    options?: RequestOptions,
  ) {
    const result = await this.request(
      { method: "tools/call", params },
      resultSchema,
      options,
    );

    // Check if the tool has an outputSchema
    const validator = this.getToolOutputValidator(params.name);
    if (validator) {
      // If tool has outputSchema, it MUST return structuredContent (unless it's an error)
      if (!result.structuredContent && !result.isError) {
        throw new McpError(
          ErrorCode.InvalidRequest,
          `Tool ${params.name} has an output schema but did not return structured content`
        );
      }

      // Only validate structured content if present (not when there's an error)
      if (result.structuredContent) {
        try {
          // Validate the structured content (which is already an object) against the schema
          const isValid = validator(result.structuredContent);

          if (!isValid) {
            throw new McpError(
              ErrorCode.InvalidParams,
              `Structured content does not match the tool's output schema: ${this._ajv.errorsText(validator.errors)}`
            );
          }
        } catch (error) {
          if (error instanceof McpError) {
            throw error;
          }
          throw new McpError(
            ErrorCode.InvalidParams,
            `Failed to validate structured content: ${error instanceof Error ? error.message : String(error)}`
          );
        }
      }
    }

    return result;
  }

  async executeChain(
    content: ChainContent,
    options?: RequestOptions,
  ): Promise<CallToolResult | undefined> {
    if (this._cachedTools.size === 0) {
      await this.listTools(undefined, options);
    }

    const structuredResults: any[] = [];
    let lastResult: CallToolResult | undefined;

    for (let i = 0; i < content.steps.length; i++) {
      const step = content.steps[i];
      const tool = this._cachedTools.get(step.name);
      if (!tool || !tool.inputSchema) {
        throw new McpError(
          ErrorCode.InvalidRequest,
          `Unknown tool or missing input schema for step ${i}: ${step.name}`,
        );
      }

      const inputValidator = this.getToolInputValidator(step.name);
      const resolvedArgs = step.arguments
        ? this.resolveRefs(step.arguments, structuredResults)
        : undefined;

      if (inputValidator) {
        const isValid = inputValidator(resolvedArgs ?? {});
        if (!isValid) {
          throw new McpError(
            ErrorCode.InvalidParams,
            `Arguments for step ${i} do not match the tool's input schema: ${this._ajv.errorsText(inputValidator.errors)}`,
          );
        }
      }

      const callParams: any = { name: step.name };
      if (
        resolvedArgs !== undefined &&
        (!(typeof resolvedArgs === "object") || Object.keys(resolvedArgs).length > 0)
      ) {
        callParams.arguments = resolvedArgs;
      }

      const result = (await this.callTool(
        callParams,
        CallToolResultSchema,
        options,
      )) as CallToolResult;

      if (result.isError) {
        throw new McpError(
          ErrorCode.InternalError,
          `Tool ${step.name} failed`,
        );
      }

      structuredResults.push(result.structuredContent);
      lastResult = result;
    }

    return lastResult;
  }

  private resolveRefs(value: unknown, results: any[]): any {
    if (Array.isArray(value)) {
      return value
        .map((v) => this.resolveRefs(v, results))
        .filter((v) => v !== undefined);
    }

    if (value && typeof value === "object") {
      const refObj = value as { [key: string]: any };
      if ("$ref" in refObj) {
        const required = refObj.required !== false;
        const defaultVal = refObj.default;
        const ref: string = refObj.$ref;
        const match = /^step:(\d+)#(.*)$/.exec(ref);
        if (!match) {
          if (required) {
            throw new McpError(
              ErrorCode.InvalidParams,
              `Invalid $ref: ${ref}`,
            );
          }
          return defaultVal;
        }
        const idx = Number(match[1]);
        const pointer = match[2] ? `/${match[2].replace(/^\//, "")}` : "";

        if (idx >= results.length || results[idx] === undefined) {
          if (required) {
            throw new McpError(
              ErrorCode.InvalidParams,
              `Unresolved $ref: ${ref}`,
            );
          }
          return defaultVal;
        }
        try {
          return this.resolveJsonPointer(results[idx], pointer);
        } catch {
          if (required) {
            throw new McpError(
              ErrorCode.InvalidParams,
              `Unresolved $ref: ${ref}`,
            );
          }
          return defaultVal;
        }
      }

      const out: any = {};
      for (const [k, v] of Object.entries(refObj)) {
        const resolved = this.resolveRefs(v, results);
        if (resolved !== undefined) {
          out[k] = resolved;
        }
      }
      return out;
    }

    return value;
  }

  private resolveJsonPointer(obj: any, pointer: string): any {
    if (!pointer || pointer === "#" || pointer === "/") {
      return obj;
    }
    const parts = pointer.split("/").slice(1).map((p) => p.replace(/~1/g, "/").replace(/~0/g, "~"));
    let current = obj;
    for (const part of parts) {
      if (current && typeof current === "object" && part in current) {
        current = current[part];
      } else {
        throw new Error("Pointer not found");
      }
    }
    return current;
  }

  private cacheToolSchemas(tools: Tool[]) {
    this._cachedToolOutputValidators.clear();
    this._cachedToolInputValidators.clear();
    this._cachedTools.clear();

    for (const tool of tools) {
      this._cachedTools.set(tool.name, tool);
      if (tool.outputSchema) {
        try {
          const validator = this._ajv.compile(tool.outputSchema);
          this._cachedToolOutputValidators.set(tool.name, validator);
        } catch {
          // Ignore schema compilation errors
        }
      }
      if (tool.inputSchema) {
        try {
          const validator = this._ajv.compile(tool.inputSchema);
          this._cachedToolInputValidators.set(tool.name, validator);
        } catch {
          // Ignore schema compilation errors
        }
      }
    }
  }

  private getToolOutputValidator(toolName: string): ValidateFunction | undefined {
    return this._cachedToolOutputValidators.get(toolName);
  }

  private getToolInputValidator(toolName: string): ValidateFunction | undefined {
    return this._cachedToolInputValidators.get(toolName);
  }

  async listTools(
    params?: ListToolsRequest["params"],
    options?: RequestOptions,
  ) {
    const result = await this.request(
      { method: "tools/list", params },
      ListToolsResultSchema,
      options,
    );

    // Cache the tools and their output schemas for future validation
    this.cacheToolSchemas(result.tools);

    return result;
  }

  async sendRootsListChanged() {
    return this.notification({ method: "notifications/roots/list_changed" });
  }
}
