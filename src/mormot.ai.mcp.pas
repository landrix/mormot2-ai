/// Model Context Protocol (MCP) Server Implementation for mORMot v2
// - part of the mormot.ai.* extension (LandrixAI)
// - licensed under a MPL/GPL/LGPL three license - see LICENSE
// - adopted into the mormot.ai.* namespace for landrix (LandrixAI) from
//   flydev-fr/mormot2-extensions
unit mormot.ai.mcp;

{
  *****************************************************************************

    - Core Types and Authentication Context
    - IInvokable Interfaces for Tools and Resources
    - RTTI-based Schema Generation
    - JSON-RPC 2.0 Protocol Processor
    - Typed Tool and Resource Base Classes
    - Main MCP Server with Tool/Resource Registry

  *****************************************************************************
}

interface

{$I mormot.defines.inc}

uses
  sysutils, // RTL Exception base type (broad catch in ExecuteRequest)
  mormot.core.base,
  mormot.core.os,
  mormot.core.unicode,
  mormot.core.text,
  mormot.core.datetime, // ISO 8601 parsers for the date arguments
  mormot.core.rtti,
  mormot.core.buffers,
  mormot.core.data,
  mormot.core.variants,
  mormot.core.json,
  mormot.core.threads,
  mormot.core.interfaces,
  mormot.core.log, // sllWarning when a foreign token verifier throws
  mormot.crypt.core; // HmacSha256 for the MRTR requestState envelope


{ ************ Core Types and Authentication Context }

const
  /// the one MCP protocol revision this server speaks
  // - the 2026-07-28 revision made MCP stateless: there is no `initialize`
  //   handshake and no version negotiation anymore. Every request carries its
  //   own version in _meta, and the server accepts or rejects it per request.
  // - this implementation is deliberately single-version ("modern" only, in the
  //   spec's terminology): earlier, handshake-based revisions are NOT served.
  //   A legacy client is answered with an error naming this version, which the
  //   spec recommends as the only diagnostic such a client can surface.
  MCP_PROTOCOL_VERSION = '2026-07-28';

  /// protocol revisions reported by server/discover and in -32022 errors
  // - single entry by design; kept as an array because the wire format is a
  //   list and consumers iterate it
  MCP_SUPPORTED_PROTOCOL_VERSIONS: array[0..0] of RawUtf8 = (
    MCP_PROTOCOL_VERSION);

  /// JSON-RPC 2.0 Error Codes
  JSONRPC_PARSE_ERROR = -32700;
  JSONRPC_INVALID_REQUEST = -32600;
  JSONRPC_METHOD_NOT_FOUND = -32601;
  JSONRPC_INVALID_PARAMS = -32602;
  JSONRPC_INTERNAL_ERROR = -32603;

  /// MCP-defined error codes (spec-reserved sub-range -32020..-32099)
  // - the codes -32001/-32003/-32004 of the draft and -32002 (resource not
  //   found) of earlier revisions MUST NOT be emitted anymore; a missing
  //   resource is a plain -32602 (Invalid params) now
  /// HTTP headers disagree with the request body, or a required header is absent
  MCP_ERROR_HEADER_MISMATCH = -32020;
  /// the request needs a client capability the client did not declare
  MCP_ERROR_MISSING_CLIENT_CAPABILITY = -32021;
  /// the requested protocol version is not implemented by this server
  MCP_ERROR_UNSUPPORTED_PROTOCOL_VERSION = -32022;

  /// a handler refused this operation for lack of an OAuth scope
  // - NOT in -32020..-32099: that sub-range is 'defined exclusively by the MCP
  //   specification' and an implementation 'MUST NOT emit any code from this
  //   sub-range that is not defined by' it (basic/index.mdx:118-128) - and the
  //   spec defines no scope code, because it settles insufficient scope on the
  //   HTTP layer (403 + WWW-Authenticate, basic/authorization/index.mdx).
  //   Which is exactly what both HTTP transports do; this code is what stdio
  //   and any other non-HTTP transport are left with.
  // - so it goes where the spec puts application-defined errors: 'outside the
  //   JSON-RPC reserved range (-32768 to -32000)' (basic/index.mdx:153-155).
  //   It used to be -32600, which claims the request object itself was
  //   malformed - it was not, the caller simply may not do this yet
  MCP_ERROR_INSUFFICIENT_SCOPE = -31001;

  /// reserved _meta keys of the MCP specification
  // - the `io.modelcontextprotocol/` prefix is reserved for MCP itself
  /// protocol version of a single request (REQUIRED on every client request)
  MCP_META_PROTOCOL_VERSION = 'io.modelcontextprotocol/protocolVersion';
  /// client capabilities relevant to a single request (REQUIRED)
  MCP_META_CLIENT_CAPABILITIES = 'io.modelcontextprotocol/clientCapabilities';
  /// client name/version, for display and logging only (optional, unverified)
  MCP_META_CLIENT_INFO = 'io.modelcontextprotocol/clientInfo';
  /// minimum log level the server should emit for this request (optional)
  MCP_META_LOG_LEVEL = 'io.modelcontextprotocol/logLevel';
  /// server name/version, echoed in every result's _meta (unverified)
  MCP_META_SERVER_INFO = 'io.modelcontextprotocol/serverInfo';
  /// correlates a notification with the subscriptions/listen request it came from
  MCP_META_SUBSCRIPTION_ID = 'io.modelcontextprotocol/subscriptionId';

  /// the prefix a mirrored tool parameter travels under (see `x-mcp-header`)
  MCP_PARAM_HEADER_PREFIX = 'Mcp-Param-';
  /// the annotation key that marks a tool parameter for header mirroring
  MCP_SCHEMA_HEADER_ANNOTATION = 'x-mcp-header';

  /// opts a request into progress notifications (string or integer)
  // - like the OTel keys below, this one is reserved WITHOUT a prefix
  // - a server may only emit notifications/progress for a token that arrived on
  //   an active request, which is why it is read per request and never stored
  MCP_META_PROGRESS_TOKEN = 'progressToken';

  /// OpenTelemetry trace context, propagated through _meta
  // - these three are the ONLY reserved keys without a prefix: the spec grants
  //   them an explicit exception from the `<labels>/` naming rule to stay
  //   compatible with the OpenTelemetry semantic conventions for MCP
  // - values MUST follow W3C Trace Context / W3C Baggage. We do not parse them
  //   (that is the observability backend's job) but we do refuse control
  //   characters when reading — a consumer that forwards the value into an
  //   outgoing HTTP header would otherwise carry a CRLF injection along
  /// W3C traceparent: version-traceid-spanid-flags of the calling span
  MCP_META_TRACEPARENT = 'traceparent';
  /// W3C tracestate: vendor-specific trace continuation data
  MCP_META_TRACESTATE = 'tracestate';
  /// W3C baggage: user-defined key/value context travelling with the trace
  MCP_META_BAGGAGE = 'baggage';

  /// values of the mandatory `resultType` field on every result
  /// the request completed and the result carries the final content
  MCP_RESULT_COMPLETE = 'complete';
  /// interim result: the server needs more input (Multi Round-Trip Request)
  MCP_RESULT_INPUT_REQUIRED = 'input_required';

  /// the retry fields a client echoes back on a Multi Round-Trip Request
  // - both live directly in `params`, NOT in params._meta (see the tools/call
  //   retry example of the spec)
  /// map of client answers, keyed by the identifiers the server assigned
  MCP_PARAM_INPUT_RESPONSES = 'inputResponses';
  /// the opaque blob the server handed out, echoed back verbatim
  MCP_PARAM_REQUEST_STATE = 'requestState';

  /// where a client asks to continue a paginated list
  // - "The cursor is an opaque string token, representing a position in the
  //   result set"; an ABSENT cursor starts at the beginning
  MCP_PARAM_CURSOR = 'cursor';
  /// where the server says a further page exists
  // - omitted entirely when the list is exhausted: "Clients SHOULD treat a
  //   missing nextCursor as the end of results"
  MCP_RESULT_NEXT_CURSOR = 'nextCursor';
  /// hard ceiling on completion/complete suggestions
  // - "Maximum 100 items per response"; the server truncates to this and sets
  //   `hasMore`, so an over-eager implementation cannot break the contract
  MCP_COMPLETION_MAX_VALUES = 100;

  /// how many entries one page of a list carries by default
  // - "Page size is determined by the server, and clients MUST NOT assume a
  //   fixed page size", so this is ours to pick and ours to change
  MCP_DEFAULT_PAGE_SIZE = 100;

  /// the ONLY three server-to-client request methods an InputRequiredResult may
  // ask for — "inputRequests values are request objects that MUST be one of
  // ElicitRequest, CreateMessageRequest, or ListRootsRequest"
  MCP_INPUT_ELICITATION = 'elicitation/create';
  MCP_INPUT_SAMPLING = 'sampling/createMessage';
  MCP_INPUT_ROOTS = 'roots/list';

  /// the clientCapabilities key each input request method requires, in the same
  // order as MCP_INPUT_METHODS
  // - "Servers MUST NOT send an inputRequests that the client has not declared
  //   support for in its capabilities."
  MCP_INPUT_METHODS: array[0..2] of RawUtf8 = (
    MCP_INPUT_ELICITATION,
    MCP_INPUT_SAMPLING,
    MCP_INPUT_ROOTS);
  MCP_INPUT_CAPABILITIES: array[0..2] of RawUtf8 = (
    'elicitation',
    'sampling',
    'roots');

  /// how long an encoded requestState stays acceptable, in seconds
  // - the spec asks for "a short expiry (TTL)" inside the integrity-protected
  //   payload: it bounds the replay window of a state blob that leaked
  MCP_REQUEST_STATE_TTL_SEC = 300;

  /// how many notifications may queue up on one subscription before it is
  // dropped as unable to keep up
  // - a bound is required, not a nicety: without one a stalled client turns
  //   every resource update into permanent memory growth
  MCP_SUBSCRIPTION_MAX_PENDING = 256;

  /// default freshness hint: 0 = immediately stale, i.e. never reuse
  // - deliberately conservative. The registry can change at any moment via
  //   RegisterTool, and without subscriptions/listen there is no invalidation
  //   signal to correct a stale client. An embedder whose registry is static
  //   raises this; a wrong-but-fast default would hand out stale tool lists.
  MCP_CACHE_TTL_DEFAULT = 0;

  /// HTTP status codes an MCP-over-HTTP transport MUST use, as decided by the
  // protocol layer in TMcpServer.PreflightRequest
  // - declared here (and not taken from mormot.net.http) so this unit stays
  //   transport-agnostic: it names the status, the transport sends it
  /// the request is dispatchable, or its error is a plain application error
  HTTP_MCP_SUCCESS = 200;
  /// malformed envelope, bad/absent _meta, unsupported version, header mismatch
  // - the spec REQUIRES 400 for -32020/-32021/-32022 and tells clients to look
  //   for a "recognized modern JSON-RPC error" in a 400 body before falling
  //   back to the legacy handshake era
  HTTP_MCP_BAD_REQUEST = 400;
  /// the server does not implement the requested RPC method (-32601)
  // - spec: "it MUST respond with 404 Not Found and a JSON-RPC error with code
  //   -32601", which distinguishes it from a legacy server's bare 404
  HTTP_MCP_NOT_FOUND = 404;
  /// the server cannot serve the request at all (not active)
  HTTP_MCP_SERVER_ERROR = 500;
  /// no token, or one this server cannot accept
  // - spec table: "401 Unauthorized — Authorization required or token invalid"
  HTTP_MCP_UNAUTHORIZED = 401;
  /// a valid token that does not carry the scopes this operation needs
  // - spec table: "403 Forbidden — Invalid scopes or insufficient permissions"
  HTTP_MCP_FORBIDDEN = 403;

  /// the well-known location of the Protected Resource Metadata document
  // - "MCP servers MUST implement OAuth 2.0 Protected Resource Metadata
  //   (RFC9728)"; it is how a client finds the authorization server at all
  MCP_WELL_KNOWN_RESOURCE = '/.well-known/oauth-protected-resource';

type
  /// Authentication context passed to tool/resource execution
  // - provides user identity and authorization information
  TMcpAuthContext = packed record
    /// whether the request carries a verified identity
    // - stays FALSE until a real auth resolver sets it; the core transport never
    //   sets it true merely because a session id is present (a session id is an
    //   opaque correlation handle, not proof of identity). A tool that gates on
    //   identity MUST treat false as "unauthenticated" and fail closed.
    IsAuthenticated: boolean;
    /// unique user identifier
    // - until a real auth resolver runs this carries only the transport session
    //   id for correlation — do NOT treat it as an authenticated principal
    UserID: RawUtf8;
    /// user display name
    UserName: RawUtf8;
    /// assigned roles for authorization
    Roles: TRawUtf8DynArray;
    /// OAuth scopes the presented access token actually carries
    // - what the token was GRANTED, not what the caller is; a scope is an
    //   upper bound on the delegation, never a role. Empty on an unauthorized
    //   request, and empty is what a scope check must fail closed on.
    Scopes: TRawUtf8DynArray;
    /// when the presented token stops being valid, as Unix seconds (0 = never)
    // - a subscriptions/listen stream can stay open for far longer than a token
    //   lives, and the one check at connect time would then keep feeding a
    //   caller whose authorization has since lapsed. The stream watches this and
    //   ends itself; a verifier that leaves it 0 opts out of that.
    ExpiresUnix: Int64;
    /// the issuer that minted the token, as established by the verifier
    // - recorded for auditing: two deployments may share a principal name
    //   while trusting different issuers, and a log line without this cannot
    //   tell them apart
    Issuer: RawUtf8;
  end;

  /// MCP-specific error information
  TMcpError = packed record
    /// JSON-RPC error code
    Code: integer;
    /// human-readable error message
    Message: RawUtf8;
    /// optional additional error data
    Data: variant;
  end;

  /// why a presented access token was refused
  // - the distinction drives the HTTP status: everything here except
  //   mtrInsufficientScope is a 401, that one is a 403
  TMcpTokenResult = (
    /// the token verified, and this server is among its intended audiences
    mtrValid,
    /// no Authorization header, or not a Bearer one
    mtrMissing,
    /// signature, format or issuer did not check out
    mtrInvalid,
    /// well-formed and authentic, but past its expiry
    mtrExpired,
    /// authentic, but minted for a DIFFERENT resource
    // - "MCP servers MUST only accept tokens specifically intended for
    //   themselves and MUST reject tokens that do not include them in the
    //   audience claim". A 401, not a 403: the token is not merely too weak
    //   here, it does not belong to this server at all.
    mtrWrongAudience,
    /// authentic and ours, but lacking a scope the operation needs
    mtrInsufficientScope);

  /// verifies the bearer tokens presented to this MCP server
  // - the ONE place a deployment plugs its identity into the protocol layer:
  //   this unit deliberately knows no keys, no JWKS and no user store, so it
  //   can stay generic while the backend decides what a valid token is
  // - "MCP servers MUST validate access tokens before processing the request"
  //   — the transport calls this ahead of any dispatch, never after
  IMcpTokenVerifier = interface(IInvokable)
    ['{2F8B5C1A-7D34-4E96-A0B2-9C5E1D7A3F60}']
    /// check one bearer token and, on success, fill in who is calling
    // - aResource is this server's canonical URI: the verifier MUST confirm the
    //   token was issued for it and return mtrWrongAudience otherwise, which is
    //   what stops a token stolen from another service from working here
    // - aAuthCtx is only meaningful when the result is mtrValid
    function VerifyToken(const aToken, aResource: RawUtf8;
      out aAuthCtx: TMcpAuthContext): TMcpTokenResult;
  end;

const
  /// the OAuth error code that goes with each refusal, in enum order
  // - RFC 6750 defines exactly three: invalid_request, invalid_token and
  //   insufficient_scope. An expired or wrong-audience token is `invalid_token`
  //   — the client cannot fix either by asking for more scope, it needs a new
  //   token, which is what that code tells it to do.
  MCP_TOKEN_ERROR: array[TMcpTokenResult] of RawUtf8 = (
    '',
    'invalid_request',
    'invalid_token',
    'invalid_token',
    'invalid_token',
    'insufficient_scope');

type

  /// MCP-specific exception class
  EMcpException = class(ESynException);

  /// raised when a JSON-RPC method is not implemented (mapped to -32601)
  EMcpMethodNotFound = class(EMcpException);

  /// raised when the params of a request are unusable (mapped to -32602)
  // - this covers "the named thing does not exist": since 2026-07-28 a missing
  //   resource is NOT its own error code anymore (the former -32002 was
  //   removed), it is a plain Invalid params
  EMcpInvalidParams = class(EMcpException);

  /// raised by a handler whose caller lacks the OAuth scope it requires
  // - the only way a per-operation scope decision can reach the transport: the
  //   token was checked before the body was read, so which scope this call
  //   needs is not yet knowable there. The transport turns this into the 403
  //   plus WWW-Authenticate challenge the spec prescribes, and the named scopes
  //   are what the client asks for in its step-up authorization.
  // - name EVERY scope the operation needs at once: "Challenging incrementally
  //   (returning one missing scope, then another on the subsequent retry)
  //   forces multiple authorization round-trips for a single operation"
  EMcpInsufficientScope = class(EMcpException)
  protected
    fScope: RawUtf8;
  public
    /// aScope is the space-separated set the operation requires
    constructor CreateScope(const aScope: RawUtf8); reintroduce;
    /// the scopes to put in the challenge, space-separated per RFC 6750
    property Scope: RawUtf8
      read fScope;
  end;

  /// raised when the client cannot serve an input request the server needs
  // (mapped to -32021 MissingRequiredClientCapability)
  // - not a server fault and not bad params: the request is well-formed, the
  //   client simply lacks a capability this call turned out to need
  EMcpInputCapabilityMissing = class(EMcpException)
  protected
    fCapabilities: TRawUtf8DynArray;
  public
    /// name the capability the client is missing, and what needed it
    // - the spec REQUIRES the error to carry `data.requiredCapabilities`: a
    //   client cannot act on a free-text message, and telling it which
    //   capability to add is the only way the retry can ever succeed
    constructor CreateCapability(const aCapability, aForMethod: RawUtf8);
    /// the missing capability names, for `error.data.requiredCapabilities`
    property Capabilities: TRawUtf8DynArray
      read fCapabilities;
  end;

  /// how a handler pushes a message onto the stream carrying its own response
  // - implemented by the transport (the Streamable HTTP one wraps each message
  //   as an SSE event); the core defines it so TMcpCallContext can carry it
  //   without depending on any particular transport
  IMcpNotificationSink = interface
    ['{6C1F9A72-4D3B-4E15-9F8A-2B6D0C7E4A31}']
    /// send one complete JSON-RPC message on this request's response stream
    procedure Send(const aJsonMessage: RawUtf8);
  end;

  /// how a handler reports progress on the request it is serving
  // - always present on TMcpCallContext, so a handler never needs a nil check;
  //   when the client sent no progressToken, or the response is not streamed,
  //   Report does nothing and says so
  IMcpProgressReporter = interface
    ['{9E4A2C58-7B16-4D3F-8A05-1C7E9B2D6F84}']
    /// emit one notifications/progress for this request
    // - aProgress MUST increase between calls; a value that does not is DROPPED
    //   rather than sent, because the spec makes the increase mandatory and a
    //   client is entitled to rely on it (progress bars go forwards)
    // - aTotal < 0 omits the optional `total`, for an unknown end point
    // - returns false when nothing went out (no token, no stream, or no increase)
    function Report(aProgress: double; aTotal: double = -1;
      const aMessage: RawUtf8 = ''): boolean;
    /// whether the client actually asked for progress on this request
    function Wanted: boolean;
  end;

  /// one tool parameter mirrored into an HTTP header via `x-mcp-header`
  TMcpHeaderParam = record
    /// the chain of `properties` keys leading to the annotated property
    // - one element for a top-level parameter, more for a nested object
    Path: TRawUtf8DynArray;
    /// the name portion: the header sent is 'Mcp-Param-' + Name
    Name: RawUtf8;
  end;
  TMcpHeaderParamDynArray = array of TMcpHeaderParam;

  /// the W3C trace context a request carried in its _meta
  // - kept verbatim: correlating spans is the observability backend's job, and
  //   a server that "corrects" a traceparent breaks the correlation it is
  //   supposed to preserve
  TMcpTraceContext = record
    /// _meta.traceparent — identifies the calling span
    TraceParent: RawUtf8;
    /// _meta.tracestate — vendor-specific continuation data
    TraceState: RawUtf8;
    /// _meta.baggage — user-defined context travelling with the trace
    Baggage: RawUtf8;
  end;

  /// what a handler knows about the request it is serving, beyond its arguments
  // - carries the two Multi Round-Trip Request (MRTR) retry fields, so a
  //   handler that asked for input on a previous round can pick the answers up
  //   on this one
  TMcpCallContext = record
    /// the JSON-RPC method being served ('tools/call', 'resources/read', …)
    Method: RawUtf8;
    /// identity of the caller, as resolved by the backend's auth resolver
    Auth: TMcpAuthContext;
    /// what the client declared it can do, from _meta.clientCapabilities
    // - a handler MUST consult this before asking for an input type: requesting
    //   something the client cannot serve is a protocol violation. The server
    //   enforces it as a backstop (see TMcpServer.ValidateInputRequests), but
    //   failing there costs the caller a round trip for nothing.
    ClientCapabilities: variant;
    /// the client's answers to a previous InputRequiredResult, or void
    // - keys are the identifiers this server assigned in `inputRequests`
    // - "If additional, unexpected parameters are provided in the
    //   InputResponses object, the server SHOULD ignore any information it does
    //   not recognize or need."
    InputResponses: variant;
    /// the opaque blob this server handed out earlier, echoed back verbatim
    // - UNVERIFIED and attacker-controlled: the client is free to forge it.
    //   "If requestState influences authorization, resource access, or business
    //   logic, servers MUST protect its integrity" — decode it through
    //   TMcpRequestStateCodec (or an equivalent) instead of trusting it. The
    //   server cannot do that for you: only the handler knows what it encoded.
    RequestState: RawUtf8;
    /// whether the request carried an `inputResponses` field at all
    // - presence, not content: an empty `{}` is a client that answered with
    //   nothing, which is still a retry and still shapes a caller-specific
    //   answer. Deciding on the value would let `{}` slip past as "absent"
    //   and let a personalized result be cached as shareable.
    HasInputResponses: boolean;
    /// whether the request carried a `requestState` field at all
    // - same reasoning: an empty string is a present-but-empty state
    HasRequestState: boolean;
    /// W3C trace context of the caller, from _meta.traceparent/tracestate/baggage
    // - empty when the client sent none, or when what it sent contained control
    //   characters (see TraceContextValue): a trace id that cannot be forwarded
    //   safely is worth less than no trace id at all
    // - handlers that call out to other services SHOULD forward these verbatim,
    //   so a tool call stays one trace across process boundaries
    Trace: TMcpTraceContext;
    /// report progress on this request — never nil, see IMcpProgressReporter
    // - a long-running tool SHOULD check Progress.Wanted before doing the extra
    //   bookkeeping a report needs; Report() itself is always safe to call
    Progress: IMcpProgressReporter;
  end;

  /// raised by a handler to answer with an InputRequiredResult instead of a
  // result: the server needs more input before it can complete the request
  // - an exception, not a return value, so it works for every handler shape
  //   (a tool returning a variant and a resource returning RawUtf8 alike) and
  //   cannot be confused with a completed result
  // - the server turns this into `resultType: "input_required"`, and rejects it
  //   on any method where the spec forbids it
  EMcpInputRequired = class(EMcpException)
  protected
    fInputRequests: variant;
    fRequestState: RawUtf8;
  public
    /// ask the client for input, and/or carry state into the retry
    // - at least one of the two MUST be given: "Servers MUST include at least
    //   one of inputRequests or requestState in every InputRequiredResult"
    // - aInputRequests is an object whose keys are server-assigned identifiers
    //   and whose values are {method, params} request objects; build it with
    //   McpInputRequest for the method-name and shape checks
    constructor Create(const aInputRequests: variant;
      const aRequestState: RawUtf8 = ''); reintroduce;
    /// the server-initiated requests the client must fulfil (may be void)
    property InputRequests: variant
      read fInputRequests;
    /// opaque state the client MUST echo back on the retry (may be '')
    property RequestState: RawUtf8
      read fRequestState;
  end;

  /// who may cache a result, i.e. the `cacheScope` field of a cacheable result
  // - an enumeration, not a string: the wire accepts exactly two values, and a
  //   free-form string lets a typo ship a successful but spec-invalid response.
  //   It also keeps the field out of the refcounted-string world, so a server
  //   reconfigured while requests are in flight cannot corrupt one (a RawUtf8
  //   read/written concurrently is not safe under FPC; a byte-sized enum is).
  TMcpCacheScope = (
    /// the response may only be reused within the SAME authorization context
    // - the safe default, and what the spec asks for on results that depend on
    //   the authenticated caller
    mcsPrivate,
    /// the response holds no user-specific data: ANY shared gateway or proxy
    // may store it and serve it to ANY other user
    // - the spec warns explicitly that this crosses authorization contexts: a
    //   `public` tools/list from an authenticated endpoint may be replayed to
    //   a different access token. Only choose it where the answer is identical
    //   for every caller.
    mcsPublic);

const
  /// the wire values of TMcpCacheScope, in enum order
  MCP_CACHE_SCOPE: array[TMcpCacheScope] of RawUtf8 = (
    'private',
    'public');

type
  /// which notification types a `subscriptions/listen` request opted into
  // - the server MUST NOT send a type the client did not ask for, so this is a
  //   whitelist, never a default-on set
  TMcpNotificationFilter = record
    /// notifications/tools/list_changed
    ToolsListChanged: boolean;
    /// notifications/prompts/list_changed (accepted, never raised: no prompts)
    PromptsListChanged: boolean;
    /// notifications/resources/list_changed
    ResourcesListChanged: boolean;
    /// resource URIs to watch, delivering notifications/resources/updated
    ResourceSubscriptions: TRawUtf8DynArray;
  end;

  /// one live `subscriptions/listen` stream, identified by its request id
  // - deliberately holds NO connection pointer: notifications are queued here
  //   by whichever thread produces them, and the thread that owns the stream
  //   drains the queue. That is what keeps a server-side push from ever
  //   touching a connection object it does not own — the use-after-free shape
  //   that the deleted session registry had.
  TMcpSubscription = class
  protected
    fId: variant;
    // who opened it, and when - the per-principal cap counts on the first,
    // the absolute lifetime on the second
    fPrincipal: RawUtf8;
    fOpenedUnix: Int64;
    fFilter: TMcpNotificationFilter;
    fPending: TRawUtf8DynArray;
    fPendingCount: integer;
    fCancelled: boolean;
    fCancelReason: RawUtf8;
    fSafe: TLightLock;
    function GetCancelled: boolean;
  public
    /// initialize for the given subscriptions/listen request id and filter
    constructor Create(const aId: variant;
      const aFilter: TMcpNotificationFilter;
      const aPrincipal: RawUtf8 = ''); reintroduce;
    /// the caller this stream was opened for ('' = unauthenticated)
    property Principal: RawUtf8
      read fPrincipal;
    /// when it was opened, as Unix seconds - see MaxSubscriptionSeconds
    property OpenedUnix: Int64
      read fOpenedUnix;
    /// release the queue and its lock
    destructor Destroy; override;
    /// queue one ready-made JSON-RPC notification for delivery
    // - called from arbitrary threads (whoever changed the tool list)
    // - a client that does not keep up must not be able to exhaust memory:
    //   past MCP_SUBSCRIPTION_MAX_PENDING the subscription is cancelled and
    //   the queue dropped. Ending the stream is the honest outcome — the
    //   client reconnects and re-reads the current state, which is exactly
    //   what it would have to do after any dropped stream.
    procedure Push(const aJson: RawUtf8);
    /// take everything queued so far; false when nothing was pending
    function Drain(out aJson: TRawUtf8DynArray): boolean;
    /// whether this filter asked for notifications about that resource URI
    function WatchesResource(const aUri: RawUtf8): boolean;
    /// mark as cancelled so the owning stream stops at its next turn
    // - aReason is echoed in the notifications/cancelled the stream sends on
    //   its way out; it is optional on the wire but the only thing that tells
    //   a client apart "the server is shutting down" from "you were too slow"
    procedure Cancel(const aReason: RawUtf8 = '');
    /// why this subscription was cancelled, for notifications/cancelled
    function CancelReason: RawUtf8;
    /// the JSON-RPC id of the originating request — also the subscription id
    property Id: variant read fId;
    /// the notification types this stream opted into
    property Filter: TMcpNotificationFilter read fFilter;
    /// set once the stream should end
    // - read through the lock: the flag is written by another thread, and on
    //   a weakly ordered architecture (our aarch64 target) an unsynchronized
    //   read has no visibility guarantee — a cancelled stream could run on
    property Cancelled: boolean read GetCancelled;
  end;

  /// the JSON-RPC methods this server dispatches
  // - resolved once from the wire name, then used by BOTH the pre-dispatch
  //   validation and the dispatch itself, so the two can never disagree about
  //   what "an implemented method" is (a transport MUST answer 404 for an
  //   unimplemented one, and it decides that before dispatching)
  TMcpMethod = (
    mcpUnknown,
    mcpDiscover,
    mcpToolsList,
    mcpToolsCall,
    mcpResourcesList,
    mcpResourcesRead,
    mcpResourcesTemplatesList,
    mcpPromptsList,
    mcpPromptsGet,
    mcpCompletionComplete,
    mcpSubscriptionsListen);


{ ************ IInvokable Interfaces for Tools and Resources }

type
  /// MCP Tool interface - represents an executable operation
  IMcpTool = interface(IInvokable)
    ['{8F3C5A1D-9E2B-4F7C-A6D8-3B9E4C5F6A7D}']
    /// return the unique tool name
    function GetName: RawUtf8;
    /// return the human-readable description
    function GetDescription: RawUtf8;
    /// return the JSON schema for input parameters as TDocVariant
    function GetInputSchema: variant;
    /// execute the tool with given arguments and auth context
    // - aArgs is a TDocVariantData containing the input parameters
    // - returns a TDocVariantData with 'content' array field
    function Execute(const aArgs: variant; const aAuthCtx: TMcpAuthContext): variant;
  end;

  /// MCP Resource interface - represents readable data
  IMcpResource = interface(IInvokable)
    ['{7E4D3B2C-8A1F-4E9D-B5C6-2A8E3D4F5B6C}']
    /// return the unique resource URI
    function GetUri: RawUtf8;
    /// return the human-readable name
    function GetName: RawUtf8;
    /// return the resource description
    function GetDescription: RawUtf8;
    /// return the MIME type of the resource content
    function GetMimeType: RawUtf8;
    /// read and return the resource content
    function Read: RawUtf8;
  end;

  /// a tool that takes part in Multi Round-Trip Requests
  // - optional: the server calls ExecuteInteractive when the tool implements
  //   this, and plain IMcpTool.Execute otherwise, so existing tools keep
  //   working untouched
  // - raise EMcpInputRequired from ExecuteInteractive to ask for input
  IMcpInteractiveTool = interface(IMcpTool)
    ['{1C4A6F2D-9B37-4E58-8A0D-6F3B2E9C4D71}']
    /// execute with the full request context, including any input responses
    function ExecuteInteractive(const aArgs: variant;
      const aContext: TMcpCallContext): variant;
  end;

  /// a resource that takes part in Multi Round-Trip Requests
  // - resources/read is one of the three methods that may answer with an
  //   InputRequiredResult, so a resource may need the retry fields too
  IMcpInteractiveResource = interface(IMcpResource)
    ['{5B8E1A3C-4D62-4F79-B1E5-8C2A7D0F3B94}']
    /// read with the full request context, including any input responses
    function ReadInteractive(const aContext: TMcpCallContext): RawUtf8;
  end;

  /// MCP Prompt interface — a server-defined message template a USER picks
  // - "Prompts are designed to be user-controlled … This refers to who decides
  //   when the prompt is used, not who authors its content". Unlike a tool, a
  //   prompt is not called by the model on its own initiative: it is offered to
  //   the person, typically as a slash command.
  IMcpPrompt = interface(IInvokable)
    ['{3E7B9D14-5C82-4A6F-B0D3-7A1E4F8C2B95}']
    /// the unique identifier clients call it by
    function GetName: RawUtf8;
    /// optional human-readable name for display ('' to omit)
    function GetTitle: RawUtf8;
    /// optional human-readable description ('' to omit)
    function GetDescription: RawUtf8;
    /// the `arguments` array published in prompts/list, or void for none
    // - each entry is {name, description?, required?}; the completion API can
    //   auto-complete these, so the names are part of the public contract
    function GetArguments: variant;
    /// render the prompt into `messages`
    // - aArgs is the client's `arguments` object (void when it sent none)
    // - return either a full result ({description?, messages:[…]}) or just the
    //   messages array — the server wraps a bare array for convenience
    // - raise EMcpInvalidParams for a missing required argument: "Missing
    //   required arguments: -32602"
    function Render(const aArgs: variant;
      const aAuthCtx: TMcpAuthContext): variant;
  end;

  /// a parameterized resource, published as an RFC 6570 URI template
  // - the template itself is never read: it tells a client which URIs it may
  //   construct, and the resulting concrete URI goes to resources/read
  // - a template that ALSO implements IMcpExpandableResourceTemplate serves the
  //   concrete URIs itself: resources/read then falls back from the exact
  //   registry lookup to template matching, so a client that builds
  //   `file:///src/main.pas` out of `file:///{path}` is answered without that
  //   exact URI having to be registered
  // - a template WITHOUT that add-on stays a pure advertisement: the URIs it
  //   describes must exist as registered resources, or a read of them is -32602
  IMcpResourceTemplate = interface(IInvokable)
    ['{6D3F8A21-4E95-4C7B-9F16-8B2D5A0E3C74}']
    /// the RFC 6570 template, e.g. 'file:///{path}' — also the registry key
    function GetUriTemplate: RawUtf8;
    /// the name clients show for the family of resources
    function GetName: RawUtf8;
    /// optional display name ('' to omit)
    function GetTitle: RawUtf8;
    /// optional description ('' to omit)
    function GetDescription: RawUtf8;
    /// optional MIME type shared by the resources it produces ('' to omit)
    function GetMimeType: RawUtf8;
  end;

  /// optional add-on to IMcpResourceTemplate: serve the concrete URIs yourself
  // - without it a template only advertises URIs; with it, resources/read
  //   resolves a URI that matches the template and calls ReadExpanded
  IMcpExpandableResourceTemplate = interface(IInvokable)
    ['{4A8E1D63-9C27-4B5F-8E30-6D1A7F2B9C05}']
    /// produce the content behind one concrete URI built from this template
    // - aVars holds the template variables as found in aUri, percent-decoded
    // - raise EMcpInvalidParams when the URI matches the shape but names
    //   nothing that exists — matching a pattern is not the same as existing
    function ReadExpanded(const aUri: RawUtf8; const aVars: variant;
      const aContext: TMcpCallContext): RawUtf8;
  end;

  /// something whose arguments completion/complete can suggest values for
  // - optional add-on to IMcpPrompt or IMcpResourceTemplate: the server offers
  //   completion for exactly those that implement it, so a prompt with free-text
  //   arguments needs no extra code
  // - aContext carries the arguments the user already filled in, so a suggestion
  //   can depend on an earlier choice ("framework" after "language")
  IMcpCompletable = interface(IInvokable)
    ['{8C5A2E76-1B49-4D03-A7F8-3E6C9B14D5A2}']
    /// suggest values for one argument, ranked by relevance
    // - aValue is what the user typed so far (possibly empty)
    // - return at most 100 entries; the server truncates beyond that and sets
    //   `hasMore`, so an over-eager implementation cannot break the response
    // - aAuthCtx identifies the caller: suggestions ARE data, and a shared
    //   server must be able to offer a user only what that user may see. A
    //   completion that ignores it leaks the shape of everything it knows —
    //   file names, record ids — to anyone who can type a prefix.
    function Complete(const aArgumentName, aArgumentValue: RawUtf8;
      const aContext: variant; const aAuthCtx: TMcpAuthContext): TRawUtf8DynArray;
  end;

  /// a prompt that takes part in Multi Round-Trip Requests
  // - prompts/get is the third method allowed to answer with an
  //   InputRequiredResult ("Servers MAY also respond to prompts/get with an
  //   InputRequiredResult"), e.g. to elicit an argument it cannot guess
  IMcpInteractivePrompt = interface(IMcpPrompt)
    ['{9A2D6E38-7F41-4B5C-8E0A-2D6B9F3C7A18}']
    /// render with the full request context, including any input responses
    function RenderInteractive(const aArgs: variant;
      const aContext: TMcpCallContext): variant;
  end;


{ ************ Multi Round-Trip Request State }

type
  /// integrity-protected encoder for the opaque MRTR `requestState` blob
  // - requestState travels through the client, which "could attempt to modify
  //   it to alter server behavior, bypass authorization checks, or corrupt
  //   server logic". This wraps the handler's own state in an HMAC-SHA256
  //   envelope that also binds it to the caller, to the request, and to a
  //   deadline — the three replay defences the spec asks for.
  // - it is a tool, not a policy: the server never decodes requestState itself
  //   (it cannot know what a handler encoded). A handler that keeps no
  //   security-relevant state may skip it, which the spec permits only when
  //   "tampering can cause nothing worse than request failure".
  TMcpRequestStateCodec = class
  protected
    fSecret: RawByteString;
    fTtlSec: integer;
    function Mac(const aPayload: RawByteString): TSha256Digest;
  public
    /// initialize with the signing secret shared by every server instance
    // - MUST be the same on all instances behind a load balancer: MCP is
    //   stateless, so the retry may well land on a different one than the round
    //   that issued the state
    // - raises EMcpException on an empty or too short secret: a codec that
    //   silently signs with nothing at all is worse than none
    constructor Create(const aSecret: RawByteString;
      aTtlSec: integer = MCP_REQUEST_STATE_TTL_SEC); reintroduce;
    /// wrap the handler's state into a signed, bound, expiring blob
    // - aPrincipal is the authenticated caller the state belongs to; a blob
    //   issued for one principal is rejected when presented by another
    // - aBinding identifies the originating request: pass the method plus a
    //   digest of the salient parameters, so state cannot be moved to a
    //   different call
    function Encode(const aState: variant; const aPrincipal, aBinding: RawUtf8): RawUtf8;
    /// verify a blob and recover the handler's state
    // - returns false — without telling the caller why — when the signature,
    //   the principal, the binding or the deadline does not check out
    function Decode(const aRequestState, aPrincipal, aBinding: RawUtf8;
      out aState: variant): boolean;
    /// how long an encoded blob stays valid, in seconds
    property TtlSec: integer
      read fTtlSec;
  end;

/// where the Protected Resource Metadata of that resource identifier lives
// - RFC 9728 INSERTS the well-known segment between host and path, it does not
//   append it: `https://example.com/public/mcp` publishes its metadata at
//   `https://example.com/.well-known/oauth-protected-resource/public/mcp`.
//   Appending would send every client to a 404 — and a client that cannot read
//   the metadata cannot find the authorization server at all.
// - a resource without a path keeps the plain root form
function McpResourceMetadataUrl(const aResource: RawUtf8): RawUtf8;

/// the path part of the well-known URL, i.e. what a transport must route
function McpResourceMetadataPath(const aResource: RawUtf8): RawUtf8;

/// does a granted scope set satisfy the scope an operation requires?
// - "Servers MUST account for scope hierarchies, where a broader scope implies
//   narrower ones": `files` covers `files:read`, and `a:b` covers `a:b:c`. The
//   separator is ':', the convention OAuth deployments use for hierarchy.
// - the implication runs one way only: holding `files:read` does NOT grant
//   `files`. Reading that backwards would turn every narrow grant into a broad
//   one, which is the whole point of scoping something narrowly.
// - an empty granted set satisfies nothing: a request without a token must fail
//   every check, not pass the ones nobody thought to guard
// - the ':' hierarchy is a CONVENTION, not something OAuth defines: scope
//   values are implementation-defined, and a deployment where `admin` and
//   `admin:delete` are unrelated permissions would see the first silently grant
//   the second. Pass aHierarchical=false there and require exact matches.
// - this is a helper for handlers to call, never a policy the server applies
//   behind your back: nothing in this unit checks scopes on its own
function McpScopeSatisfied(const aGranted: TRawUtf8DynArray;
  const aRequired: RawUtf8; aHierarchical: boolean = true): boolean;

/// extract the token of an `Authorization: Bearer …` header value
// - returns '' when the header is absent, empty, or not the Bearer scheme;
//   the scheme name is case-insensitive per RFC 7235, the token is not
function McpBearerToken(const aAuthorizationHeader: RawUtf8): RawUtf8;

/// the HTTP status an MCP-over-HTTP transport MUST send for a finished response
// - the spec pins three of its own error codes to 400 and -32601 to 404. Two of
//   those can only be decided AFTER a handler ran (-32021 depends on what the
//   handler turned out to need), so a transport cannot rely on the preflight
//   alone: it has to look at the response it is about to send.
// - a body that is not a request at all (-32600, -32700) is a 400 as well: the
//   spec pins no status to it, but this unit's own HTTP transport answers its
//   preflight with 400, and a server mounted as a route on a foreign HTTP host
//   (which only has the finished response) must not answer the same body
//   differently
// - every other outcome, including an application-level -32602 or -32603, is a
//   perfectly ordinary 200 carrying a JSON-RPC error
function McpHttpStatus(const aResponseJson: RawUtf8): integer;

/// build one entry of an InputRequiredResult's `inputRequests` map
// - rejects any method other than the three the spec allows, so a typo becomes
//   a loud server-side failure instead of a response no client understands
function McpInputRequest(const aMethod: RawUtf8; const aParams: variant): variant;

/// wrap a list position into the opaque cursor a client gets handed
// - the position is the NAME of the last entry delivered, not its index: a
//   keyset cursor still points at the right place after entries are registered
//   or removed, which is what "Servers SHOULD provide stable cursors" asks for.
//   An index would silently skip or repeat entries across such a change.
// - base64uri is not obfuscation, it is a fence: a cursor that looks like a
//   plain name invites clients to build one themselves, and the spec forbids
//   exactly that ("Don't attempt to parse or modify cursors")
function McpEncodeCursor(const aAfterName: RawUtf8): RawUtf8;

/// unwrap a cursor back into the list position it names
// - returns false when the token is not one we minted, which the caller turns
//   into -32602 ("Invalid cursors SHOULD result in an error with code -32602")
// - an EMPTY cursor string decodes to an empty position and is VALID: the spec
//   is explicit that "an empty string is a valid cursor and thus MUST NOT be
//   treated as the end of results". It simply starts from the beginning.
function McpDecodeCursor(const aCursor: RawUtf8; out aAfterName: RawUtf8): boolean;

/// read the pagination cursor out of a request's params
// - returns whether a cursor was SUPPLIED, which is not the same as whether it
//   is non-empty: `cursor: ""` is a valid cursor per the spec, so presence has
//   to be tested on the key, never on the value
function McpRequestCursor(const aParams: variant; out aCursor: RawUtf8): boolean;

/// cut one page out of a SORTED name list, starting after the cursor position
// - aNames MUST be sorted: a cursor over an unordered set (a dictionary
//   enumeration, say) would repeat some entries and skip others as soon as the
//   registry changes between two pages
// - returns the index range [aFirst, aLast] to emit, and aNextCursor as the
//   token for the following page ('' when this page is the last one)
// - raises EMcpInvalidParams on a malformed cursor
procedure McpPageRange(const aNames: TRawUtf8DynArray; const aCursor: RawUtf8;
  aHasCursor: boolean; aPageSize: integer;
  out aFirst, aLast: PtrInt; out aNextCursor: RawUtf8);


{ ************ RTTI-based Schema Generation }

const
  /// how many levels of nested records and arrays a generated schema describes
  // - what is below is published by its type only
  MCP_SCHEMA_MAX_DEPTH = 8;

type
  /// Generate JSON schema from Object RTTI
  // - type, properties and required fields, the items of the arrays and the
  //   fields of the nested records
  TMcpSchemaGenerator = class
  public
    /// Returns a TDocVariantData with schema structure
    // - aOptional names the properties (case-insensitive) that must NOT be
    //   listed as required: RTTI carries no optional marker, so the tool has
    //   to say which of its fields a caller may leave out. A field of a nested
    //   record, or of the records of an array, is named by its path, e.g.
    //   'lines.comment'
    // - aToolInput: the schema is a TOOL's inputSchema, which TMcpToolBase
    //   enforces. Only then do integer properties publish `minimum`/`maximum`
    //   and does a RawJson property publish no type at all. Without it - the
    //   ChatStructured path (mormot.ai.llm.structured), whose schema goes to an
    //   LLM provider's structured-output mode - the output stays as before:
    //   providers reject numeric bounds or a missing `type` in strict mode, and
    //   nothing on that path would enforce them anyway
    // - the fields of a nested record, and of the records of an array, are
    //   listed as well, down to MCP_SCHEMA_MAX_DEPTH levels (a record may hold
    //   an array of itself). The nested record needs its own RTTI: without
    //   extended record RTTI, call Rtti.RegisterFromText for it first, or it
    //   stays a plain "object"
    // - TDateTime, TDateTimeMS, TDate and TTimeLog are ISO 8601 text, told in
    //   the "description": the "date-time" format requires a time zone, which
    //   none of them has, and the native engine refuses the keyword "format".
    //   Rtti.RegisterFromText reads "TDate" as TDateTime, so such a field is
    //   described with a time
    class function GenerateSchema(aTypeInfo: PRttiInfo;
      const aOptional: TRawUtf8DynArray = nil; aToolInput: boolean = false): variant;
    /// the JSON Schema `type` published for a record field
    class function JsonTypeOf(aRtti: TRttiCustom): RawUtf8;
    /// the value range of an integer record field narrower than Int64
    // - false for Int64 (and non-integer types): every JSON integer the parser
    //   hands over already fits, so there is no bound to publish or enforce
    class function IntegerRange(aRtti: TRttiCustom; out aMin, aMax: Int64): boolean;
    /// '' if aValue is acceptable for a field of type aRtti, else what was expected
    // - checks the value the JSON parser produced BEFORE RecordLoadJson converts
    //   it: that conversion is lenient on purpose (it truncates 0.5, parses "5",
    //   and wraps 4294967297 into a 32-bit field), so after it a mismatch can no
    //   longer be seen
    // - null counts as absent for an optional field and is refused otherwise
    // - ONLY fields of the plain standard types are judged, matched by TypeInfo
    //   IDENTITY: Integer, Cardinal, Int64, QWord, Byte, Word, Boolean, RawUtf8,
    //   string, UnicodeString, WideString, Double, Single, Currency. Not
    //   ShortInt/SmallInt: mORMot files them under ptByte/ptWord and loads them
    //   UNSIGNED (GetCardinal), so -1 arrives as 0 - judging the sent value would
    //   approve a number the tool never sees
    // - TDateTime, TDateTimeMS and TDate are judged too, but take both forms the
    //   loader reads, a number and ISO 8601 text: any other text ("tomorrow",
    //   "31.12.2026") is loaded as 0 with no error, so the tool would run on a
    //   date nobody sent. A time zone in the text is ignored by the loader
    // - any other type of its own - `type TTimeLog = type Int64`, enumerations, chars, RawJson, records, sets, arrays - has a
    //   distinct TypeInfo and may have a second valid JSON form (ISO text, a
    //   name, any JSON value) or a custom serializer; RecordLoadJson stays the
    //   judge for those. Deciding by RTTI kind or parser id was tried and was
    //   too broad: aliases share both, and RegisterCustomSerializerFunction
    //   leaves no trace on them
    // - an integer field takes a JSON integer, and a whole number the parser
    //   delivers as Currency (2.0 - up to four decimals, no exponent, under
    //   _JsonFastFloat): Currency is exact and is written back as a plain
    //   integer. NOT a Double: Execute re-serializes the arguments before
    //   RecordLoadJson, and a large Double (2e9) is written back in exponent
    //   form and read by its leading digits - the tool would run on 2 instead of
    //   the 2000000000 checked here. Refused across the board, also where it
    //   would have been harmless (1e3), rather than reasoning about magnitudes
    // - a process that re-registers the JSON serializer of one of these
    //   STANDARD types (RegisterCustomSerializer on TypeInfo(Integer) …) changes
    //   their wire form everywhere; that is not supported here
    class function ArgumentTypeError(aRtti: TRttiCustom; const aValue: variant;
      aOptional: boolean): RawUtf8;
  end;


{ ************ JSON-RPC 2.0 Protocol Processor }

type
  /// outcome of TMcpJsonRpcProcessor.ParseRequestEx
  // - mrpParseError and mrpInvalidRequest are answered with -32700 and -32600,
  //   both with "id": null: JSON-RPC 2.0 §5.1 for a body whose id could not be
  //   determined
  TMcpRequestParse = (
    mrpValid,
    mrpParseError,
    mrpInvalidRequest);

  /// Stateless JSON-RPC 2.0 request/response processor for MCP
  // - handles all MCP protocol methods
  TMcpJsonRpcProcessor = class
  private
    fServerName: RawUtf8;
    fServerVersion: RawUtf8;
    fAdvertiseListNotifications: boolean;
    // id -> settings object, advertised as ServerCapabilities.extensions
    // - guarded: RegisterExtension is deliberately callable after Start (the
    //   sister setters lock themselves down with CheckNotStarted, this one is
    //   documented as open and the suite uses it that way), while HandleDiscover
    //   reads and copies it per request on a 32-thread pool. Registering a
    //   capability must not be able to tear a discover response.
    fExtensions: TDocVariantData;
    fExtensionsSafe: TLightLock;
    function CreateResponse(const aRequestId: variant): variant;
    function CreateErrorResponse(const aRequestId: variant;
      aErrorCode: integer; const aErrorMsg: RawUtf8; const aData: variant): variant;
  public
    /// initialize with server information
    constructor Create(const aServerName, aServerVersion: RawUtf8);
    /// parse JSON-RPC request and return method name and params
    // - returns false for anything ParseRequestEx does not report as mrpValid
    function ParseRequest(const aJson: RawUtf8;
      out aMethod: RawUtf8; out aParams: variant; out aRequestId: variant): boolean;
    /// parse JSON-RPC request, telling a parse error from an invalid request
    // - mrpParseError: aJson is not one complete JSON value (-32700)
    // - mrpInvalidRequest: valid JSON, but not a request envelope (-32600): no
    //   object, missing or wrong "jsonrpc", no string "method", scalar "params",
    //   or an "id" that is neither a string nor an integer (McpIsValidRequestId)
    // - on mrpValid a void aRequestId means the "id" member is ABSENT, i.e. a
    //   notification; "id": null is refused instead, since MCP forbids a null id
    //   and JSON-RPC only calls a request without the member a notification
    function ParseRequestEx(const aJson: RawUtf8; out aMethod: RawUtf8;
      out aParams: variant; out aRequestId: variant): TMcpRequestParse;
    /// create a successful JSON-RPC response
    // - stamps the mandatory `resultType` and the server identity into the
    //   result, so every handler can return its payload unadorned
    // - aResultType is the mandatory `resultType` field; it stays 'complete'
    //   except for the interim result of a Multi Round-Trip Request
    function CreateSuccessResponse(const aRequestId, aResult: variant;
      const aResultType: RawUtf8 = MCP_RESULT_COMPLETE): RawUtf8;
    /// create an error JSON-RPC response
    function CreateError(const aRequestId: variant; aErrorCode: integer;
      const aErrorMsg: RawUtf8): RawUtf8; overload;
    /// create an error JSON-RPC response carrying a `data` member
    // - used for the MCP errors that MUST report details (-32021 lists the
    //   missing capabilities, -32022 the supported versions)
    function CreateError(const aRequestId: variant; aErrorCode: integer;
      const aErrorMsg: RawUtf8; const aData: variant): RawUtf8; overload;
    /// advertise an optional extension in ServerCapabilities.extensions
    // - aId MUST satisfy McpIsValidExtensionId (prefixed, reverse-DNS style);
    //   an invalid id raises, because silently dropping it would leave the
    //   server claiming core-only support while its handlers assume otherwise
    // - aSettings is the extension's own settings object; pass a void variant
    //   for "supported, no settings", which the spec spells as `{}`
    // - registering the same id twice replaces the settings
    procedure RegisterExtension(const aId: RawUtf8;
      const aSettings: variant); overload;
    /// advertise an extension that has no settings of its own
    procedure RegisterExtension(const aId: RawUtf8); overload;
    /// `io.modelcontextprotocol/serverInfo` value (name + version)
    function ServerInfo: variant;
    /// stamp `resultType` and `_meta.serverInfo` onto a handler payload
    // - resultType is REQUIRED on every result since 2026-07-28; serverInfo is
    //   a SHOULD that replaces the identity formerly sent once in `initialize`
    // - raises EMcpException if aResult is neither void nor a JSON object: the
    //   spec has no non-object result, and silently dropping such a payload
    //   would ship an empty success response instead of surfacing the bug
    function FinalizeResult(const aResult: variant;
      const aResultType: RawUtf8): variant;
    // (a response produced outside the dispatch is finalized by
    // TMcpServer.FinalizeHookResponse, which also knows the caching config)
    /// validate the per-request protocol metadata in `params._meta`
    // - since the protocol is stateless, EVERY request must carry its version
    //   and the client capabilities; there is no connection state to fall back on
    // - returns false and fills aError with -32602 (a required field is absent)
    //   or -32022 (the version is not the one we speak, incl. its `data`)
    function ValidateRequestMeta(const aParams: variant;
      out aError: TMcpError): boolean;
    /// handle the mandatory 'server/discover' RPC
    // - reports supported versions, capabilities and identity in one round trip
    function HandleDiscover: variant;
    /// the server name reported in server/discover and in every result's _meta
    property ServerName: RawUtf8 read fServerName write fServerName;
    /// the server version reported alongside ServerName
    property ServerVersion: RawUtf8 read fServerVersion write fServerVersion;
    /// whether server/discover advertises the list-change notifications
    // - true (the default) announces tools/prompts/resources `listChanged` and
    //   resources `subscribe`: the bundled transports deliver them through
    //   subscriptions/listen
    // - set it to false when the server is mounted on a foreign route that only
    //   calls ExecuteRequest and cannot stream: a capability the client cannot
    //   receive is a promise this server would not keep. The capability objects
    //   themselves stay, empty - tools/prompts/resources are still served.
    // - set it before Start: it is read per request without a lock
    property AdvertiseListNotifications: boolean
      read fAdvertiseListNotifications write fAdvertiseListNotifications;
  end;


{ ************ Typed Tool Base Classes }

type
  /// base class for MCP tools whose arguments are parsed into a record
  // - not generic, so it builds on every compiler mORMot 2 supports, Delphi 7
  //   included; TMcpToolBase<T> below is a thin typed shell over it wherever
  //   the compiler has generics
  // - the record is described by its RTTI: the JSON schema, the required and
  //   type checks and the parsing all come from it. On a compiler without
  //   extended record RTTI (Delphi 7, FPC 3.2) register the layout once with
  //   Rtti.RegisterFromText before the first call - otherwise the record has
  //   no fields to publish or to fill
  TMcpRecordTool = class(TInterfacedObject, IMcpTool)
  protected
    fName: RawUtf8;
    fDescription: RawUtf8;
    fParamsInfo: PRttiInfo;
    // property path -> header name, applied on top of the generated schema
    fMirrored: TMcpHeaderParamDynArray;
    // lowercased names of the parameters a caller may omit (MarkOptional)
    fOptional: TRawUtf8DynArray;
    /// compare the arguments with what the schema publishes
    // - aMissing lists the required parameters which are absent, aInvalid
    //   "name (expected ...)" for each SENT one of another type, '' for none
    // - walks the nested records and arrays the schema describes, and names
    //   what it finds there by its path, e.g. 'lines[1].qty'
    // - arguments the record does not declare are not judged here: they are
    //   tolerated on purpose (see TypedToolRefusesArgumentsThatDoNotParse)
    procedure CheckArguments(aArgs: PDocVariantData;
      out aMissing, aInvalid: RawUtf8);
    /// the RTTI of the argument record
    // - raises EMcpException when the tool was built without CreateTyped (the
    //   inherited parameterless Create): no record, nothing to publish or parse
    function ParamsRtti: TRttiCustom;
    /// override this to implement the tool logic
    // - aParams is the parsed argument record, of the type given to
    //   CreateTyped: cast it to that type, e.g. TMyParams(aParams)
    // - the record is zeroed, filled from the arguments, and finalized again
    //   after this call - never keep a pointer to it
    function ExecuteRecord(const aParams;
      const aAuthCtx: TMcpAuthContext): variant; virtual; abstract;
  public
    /// initialize with the record type of the arguments, a name and a description
    // - raises EMcpException if aParamsInfo is not a record type
    constructor CreateTyped(aParamsInfo: PRttiInfo;
      const aName, aDescription: RawUtf8);
    /// mirror one parameter into the `Mcp-Param-<aHeaderName>` HTTP request
    /// header, so intermediaries can route on it without parsing the body
    // - aPropertyPath is the dotted path from the schema root ('region', or
    //   'target.region' for a nested object); every step MUST be a real
    //   property of the parameter record, or the annotation lands nowhere
    // - the parameter must be of type string, integer or boolean — `number` is
    //   excluded by the spec, since a float has no single decimal form to
    //   compare a header against
    // - NEVER mark a secret this way: header values are visible to every
    //   intermediary on the path, which is the entire point of the feature
    // - raises when the resulting schema would violate a constraint, at wiring
    //   time rather than on the first call
    procedure MirrorToHeader(const aPropertyPath, aHeaderName: RawUtf8);
    /// declare parameters a caller may leave out
    // - RTTI has no concept of an optional field, so without this every
    //   parameter is published as `required` - a contract this class did not
    //   keep, since a missing one simply parsed into its zero value. Clients
    //   SHOULD validate against inputSchema, so the over-declaration was
    //   externally visible and rejected calls the server would have taken.
    // - what is NOT declared optional here is now also ENFORCED: a call
    //   leaving out a required parameter is refused with isError instead of
    //   running the tool on a zero the caller never sent
    // - names are matched case-insensitively; every one MUST be a real
    //   property of the parameter record, or this raises at wiring time
    // - a field of a nested record, or of the records of an array, is named by
    //   its path with no index: 'lines.comment'
    procedure MarkOptional(const aPropertyNames: array of RawUtf8);
    /// IMcpTool implementation
    function GetName: RawUtf8;
    function GetDescription: RawUtf8;
    function GetInputSchema: variant;
    function Execute(const aArgs: variant; const aAuthCtx: TMcpAuthContext): variant;
    /// the record type the arguments are parsed into
    property ParamsInfo: PRttiInfo
      read fParamsInfo;
  end;

{$ifdef HASGENERICS}
  /// Generic base class for strongly-typed MCP tools
  // - T is the input parameters record type
  // - automatically generates JSON schema from T's RTTI
  // - only a typed shell over TMcpRecordTool: everything but the typed
  //   ExecuteTyped lives there, so both compile the same checks
  TMcpToolBase<T: record> = class(TMcpRecordTool)
  protected
    function ExecuteRecord(const aParams;
      const aAuthCtx: TMcpAuthContext): variant; override;
    /// override this to implement tool logic
    function ExecuteTyped(const aParams: T; const aAuthCtx: TMcpAuthContext): variant; virtual; abstract;
  public
    /// initialize with tool name and description
    constructor Create(const aName, aDescription: RawUtf8); virtual;
  end;
{$endif HASGENERICS}


{ ************ Resource Base Class }

type
  /// Abstract base class for MCP resources
  TMcpResourceBase = class(TInterfacedObject, IMcpResource)
  protected
    fUri: RawUtf8;
    fName: RawUtf8;
    fDescription: RawUtf8;
    fMimeType: RawUtf8;
    /// override this to provide resource content
    function GetContent: RawUtf8; virtual; abstract;
  public
    /// initialize with resource metadata
    constructor Create(const aUri, aName, aDescription, aMimeType: RawUtf8); virtual;
    /// IMcpResource implementation
    function GetUri: RawUtf8;
    function GetName: RawUtf8;
    function GetDescription: RawUtf8;
    function GetMimeType: RawUtf8;
    function Read: RawUtf8;
  end;


{ ************ Main MCP Server with Registry }

type
  /// value arrays of the TMcpServer registries (TSynDictionary needs their RTTI)
  TMcpToolDynArray = array of IMcpTool;
  TMcpResourceDynArray = array of IMcpResource;
  TMcpPromptDynArray = array of IMcpPrompt;
  TMcpResourceTemplateDynArray = array of IMcpResourceTemplate;

  /// Main MCP server with tool/resource registry
  // - thread-safe registration and execution
  // - processes JSON-RPC requests
  TMcpServer = class(TSynPersistent)
  private
    // the registries: plain TSynDictionary (keys case-sensitive, one value per
    // key) instead of generic collections, so the core builds on every
    // compiler; the values are the matching interface, see the Create
    fTools: TSynDictionary; // name -> IMcpTool
    fResources: TSynDictionary; // uri -> IMcpResource
    fPrompts: TSynDictionary; // name -> IMcpPrompt
    fTemplates: TSynDictionary; // uriTemplate -> IMcpResourceTemplate
    fProcessor: TMcpJsonRpcProcessor;
    fActive: boolean;
    fSafe: TLightLock;
    fListCacheTtlMs: integer;
    fReadCacheTtlMs: integer;
    fSchemaMaxDepth: integer;
    fSchemaMaxNodes: integer;
    fListCacheScope: TMcpCacheScope;
    fReadCacheScope: TMcpCacheScope;
    fSubscriptions: array of TMcpSubscription;
    fSubscriptionSafe: TLightLock;
    fMaxSubscriptions: integer;
    fMaxPerPrincipal: integer;
    fMaxSubscriptionSeconds: integer;
    fListPageSize: integer;
    fTokenVerifier: IMcpTokenVerifier;
    fAuthResource: RawUtf8;
    fAuthorizationServers: TRawUtf8DynArray;
    fScopesSupported: TRawUtf8DynArray;
    procedure SetScopesSupported(const aScopes: TRawUtf8DynArray);
    procedure SetTokenVerifier(const aVerifier: IMcpTokenVerifier);
    procedure SetAuthResource(const aResource: RawUtf8);
    /// refuse an authorization setting once requests can already be running
    procedure CheckNotStarted(const aWhat: RawUtf8);
    /// queue one notification on every subscription that opted into it
    // - aUri selects the watchers for notifications/resources/updated and is
    //   ignored (and empty) for the list-changed notifications
    procedure Broadcast(const aNotification, aUri: RawUtf8);
    /// the actual preflight — hands the parsed request back so the dispatch
    // does not have to parse the very same body a second time
    function Preflight(const aRequestJson: RawUtf8; out aMethod: RawUtf8;
      out aParams, aRequestId: variant; out aErrorJson: RawUtf8;
      out aHttpStatus: integer): boolean;
    /// stamp the mandatory caching hints onto a cacheable result
    // - does nothing for the methods the spec does not list as cacheable
    // - aPersonalized forces the conservative hint on a result that was shaped
    //   by MRTR input responses (see the implementation for why)
    procedure AddCacheHints(var aResult: variant; aMethod: TMcpMethod;
      aPersonalized: boolean = false);
    /// gather everything a handler may need beyond its own arguments
    function CallContext(const aParams: variant; const aMethod: RawUtf8;
      const aAuthCtx: TMcpAuthContext;
      const aSink: IMcpNotificationSink = nil): TMcpCallContext;
    /// turn a handler's EMcpInputRequired into the interim result document
    function InputRequiredResult(const aInputRequests: variant;
      const aRequestState: RawUtf8): variant;
    /// build the -32021 response, carrying the capabilities the spec requires
    function CapabilityError(const aRequestId: variant;
      aError: EMcpInputCapabilityMissing): RawUtf8;
    function ExecuteToolCall(const aParams: variant;
      const aContext: TMcpCallContext): variant;
    function ExecuteResourceRead(const aParams: variant;
      const aContext: TMcpCallContext): variant;
    /// resolve a URI that no registered resource claims against the templates
    // - false when no expandable template matches, which is the -32602 case
    function ReadFromTemplate(const aUri: RawUtf8;
      const aContext: TMcpCallContext;
      out aContent, aMimeType: RawUtf8): boolean;
    function ListTools(const aParams: variant): variant;
    function ListResources(const aParams: variant): variant;
    function ListPrompts(const aParams: variant): variant;
    function ListResourceTemplates(const aParams: variant): variant;
    function GetPrompt(const aParams: variant;
      const aContext: TMcpCallContext): variant;
    function CompleteArgument(const aParams: variant;
      const aAuthCtx: TMcpAuthContext): variant;
    /// sorted key snapshot of a registry, taken under the lock
    function SortedKeys(aRegistry: TSynDictionary): TRawUtf8DynArray;
    function SortedToolNames: TRawUtf8DynArray;
    function SortedResourceUris: TRawUtf8DynArray;
    function SortedPromptNames: TRawUtf8DynArray;
    function SortedTemplateUris: TRawUtf8DynArray;
  public
    /// initialize the MCP server
    constructor Create(const aServerName: RawUtf8 = 'M-MCP-Server';
      const aServerVersion: RawUtf8 = '1.0.0'); reintroduce;
    /// finalize and release resources
    destructor Destroy; override;
    /// register a tool implementation
    // - thread-safe, can be called before or after Start
    // - raises on a taken name or an unusable schema, and the tool passed in is
    //   released then: RegisterTool(TMyTool.Create(…)) does not leak
    // - the four Register* methods take their interface WITHOUT const, unlike
    //   the usual mORMot style, and must keep it that way: a freshly created
    //   object passed to a const interface parameter is never reference-
    //   counted, so when the registration raised nobody freed it
    procedure RegisterTool(aTool: IMcpTool);
    /// register a resource implementation
    // - thread-safe
    procedure RegisterResource(aResource: IMcpResource);
    /// unregister a tool by name
    function UnregisterTool(const aName: RawUtf8): boolean;
    /// unregister a resource by URI
    function UnregisterResource(const aUri: RawUtf8): boolean;
    /// register a prompt template
    // - thread-safe
    procedure RegisterPrompt(aPrompt: IMcpPrompt);
    /// unregister a prompt by name
    function UnregisterPrompt(const aName: RawUtf8): boolean;
    /// register a parameterized resource (RFC 6570 URI template)
    // - thread-safe; broadcasts resources/list_changed, since a template is
    //   part of what the resource surface offers
    procedure RegisterResourceTemplate(aTemplate: IMcpResourceTemplate);
    /// unregister a resource template by its URI template
    function UnregisterResourceTemplate(const aUriTemplate: RawUtf8): boolean;
    /// the `x-mcp-header` annotations of one registered tool
    // - empty for an unknown tool: that is a -32602 the dispatcher reports, not
    //   a header problem, and answering -32020 here would hide the real cause
    // - empty as well when the tool's schema carries no annotation
    function ToolHeaderParams(const aToolName: RawUtf8): TMcpHeaderParamDynArray;
    /// advertise an optional extension in the capabilities of server/discover
    // - forwards to Processor.RegisterExtension; see there for the id rules
    // - the core protocol stays untouched: an extension only becomes visible
    //   here, and a client that ignores it keeps getting core behaviour
    procedure RegisterExtension(const aId: RawUtf8;
      const aSettings: variant); overload;
    /// advertise an extension that has no settings of its own
    procedure RegisterExtension(const aId: RawUtf8); overload;
    /// start the server (activates tool/resource access)
    procedure Start;
    /// stop the server
    procedure Stop;
    /// process a JSON-RPC request and return JSON response
    // - no session parameter: protocol-level sessions were removed in
    //   2026-07-28. State that must span requests is passed as explicit,
    //   server-minted handles in the tool arguments instead.
    // - runs PreflightRequest first, so no dispatch can ever happen on a
    //   request the protocol layer would reject
    function ExecuteRequest(const aRequestJson: RawUtf8): RawUtf8; overload;
    /// dispatch on behalf of an already-authenticated caller
    // - the transport verified the token; without handing the resulting context
    //   down, every tool would see an unauthenticated caller no matter what was
    //   presented, and Scopes/Roles/Issuer would exist but never arrive
    function ExecuteRequest(const aRequestJson: RawUtf8;
      const aAuthCtx: TMcpAuthContext): RawUtf8; overload;
    /// dispatch, reporting a per-operation scope refusal back to the transport
    // - a handler raising EMcpInsufficientScope cannot be answered with a
    //   JSON-RPC error: the spec wants HTTP 403 plus a WWW-Authenticate naming
    //   the missing scopes, and only the transport can send those. Returning it
    //   explicitly beats letting the exception escape into the HTTP worker.
    // - aScopeChallenge is non-empty exactly when the caller must answer 403
    // - aSink, when given, is where a handler's notifications/progress go: it
    //   is the stream carrying THIS request's response. Passing nil (stdio, a
    //   buffered JSON answer) makes progress reporting a no-op instead of an
    //   error — the client only ever gets a hint it asked for, never a failure
    function ExecuteRequest(const aRequestJson: RawUtf8;
      const aAuthCtx: TMcpAuthContext; out aScopeChallenge: RawUtf8;
      const aSink: IMcpNotificationSink = nil): RawUtf8;
      overload;
    /// open a subscriptions/listen stream for an already-validated request
    // - the caller (a transport) owns the returned object and MUST pass it to
    //   CloseSubscription when its stream ends, whatever ends it
    // - returns nil when MaxSubscriptions is already reached: an unbounded
    //   number of long-lived streams would exhaust the HTTP worker pool, so
    //   refusing is a availability guard, not a protocol decision
    // - aPrincipal is the caller (TMcpAuthContext.UserID, '' when there is no
    //   verifier): the per-principal cap counts against it, so one caller
    //   cannot take every slot and lock everyone else out
    function OpenSubscription(const aRequestId, aParams: variant;
      const aPrincipal: RawUtf8 = ''): TMcpSubscription;
    /// end a subscription and release it
    procedure CloseSubscription(aSubscription: TMcpSubscription);
    /// how many subscriptions/listen streams are currently open
    function SubscriptionCount: integer;
    /// ask every open stream to end, without waiting for them
    // - for an orderly shutdown: each owning thread notices at its next turn,
    //   sends the graceful-closure response and releases its subscription
    procedure CancelAllSubscriptions;
    /// the first message on a stream: what the server agreed to deliver
    // - MUST precede every notification of that subscription
    function SubscriptionAcknowledgement(
      aSubscription: TMcpSubscription): RawUtf8;
    /// the notifications/cancelled a server-side teardown MUST send
    // - sent before SubscriptionEndResponse: this says why the stream ends,
    //   the empty result then closes the long-lived request itself
    function SubscriptionCancelledNotification(
      aSubscription: TMcpSubscription): RawUtf8;
    /// the empty result that ends a subscription gracefully
    // - lets a client tell an orderly shutdown from a dropped connection
    function SubscriptionEndResponse(aSubscription: TMcpSubscription): RawUtf8;
    /// tell subscribers the tool list changed
    // - call after RegisterTool/UnregisterTool; only streams that opted into
    //   toolsListChanged receive it
    procedure NotifyToolsListChanged;
    /// tell subscribers the resource list changed
    procedure NotifyResourcesListChanged;
    /// tell subscribers the prompt list changed
    // - only streams that opted into promptsListChanged receive it
    procedure NotifyPromptsListChanged;
    /// tell subscribers watching that URI that the resource changed
    procedure NotifyResourceUpdated(const aUri: RawUtf8);
    /// finalize a response produced OUTSIDE the dispatch (a streaming hook)
    // - a hook answering e.g. tools/call replaces the handler, not the
    //   protocol: its result still needs resultType, serverInfo and — when the
    //   method is a cacheable one — the mandatory caching hints
    // - takes the whole REQUEST body, not just its method name: the MRTR rules
    //   (no caching hints on an interim result, no shareable cache on a retry)
    //   depend on the request's params, and a hook that answers a round trip
    //   must obey them exactly as the dispatcher does
    function FinalizeHookResponse(const aResponseJson,
      aRequestJson: RawUtf8): RawUtf8;
    /// validate a request WITHOUT dispatching it
    // - checks the JSON-RPC envelope, the mandatory per-request _meta and
    //   whether the method exists at all — everything that decides the HTTP
    //   status of a Streamable HTTP response
    // - returns true when the request may be dispatched (aHttpStatus 200)
    // - returns false with the ready-to-send JSON-RPC error in aErrorJson and
    //   the status the transport MUST use: 400 for a malformed envelope, bad
    //   _meta or an unsupported version, 404 for an unimplemented method
    // - transports MUST call this before handing a request to any streaming
    //   hook: a hook that answers a request the protocol layer rejects would
    //   execute unvalidated input (and skip resultType/serverInfo entirely)
    function PreflightRequest(const aRequestJson: RawUtf8;
      out aErrorJson: RawUtf8; out aHttpStatus: integer): boolean;
    /// reject an InputRequiredResult the spec would not allow on the wire
    // - the server calls this on every EMcpInputRequired before answering, so a
    //   handler cannot put a malformed or forbidden interim result on the wire
    // - public so a handler can check its own construction up front: failing
    //   here costs a round trip, failing at raise-time costs the whole call
    // - raises EMcpInputCapabilityMissing when the client did not declare the
    //   needed capability (-32021), and EMcpException on anything else, which
    //   is a defect in the calling handler and becomes -32603
    procedure ValidateInputRequests(const aInputRequests: variant;
      const aRequestState: RawUtf8; aMethod: TMcpMethod;
      const aClientCapabilities: variant);
    /// whether this server refuses unauthenticated requests
    // - simply "a verifier is plugged in": authorization is OPTIONAL in MCP,
    //   and every auth path below is a no-op while this is false
    function IsProtected: boolean;
    /// the RFC 9728 Protected Resource Metadata document, as JSON
    // - "MCP servers MUST implement OAuth 2.0 Protected Resource Metadata";
    //   it is served unauthenticated at MCP_WELL_KNOWN_RESOURCE, since a client
    //   reads it precisely because it does not have a token yet
    function ProtectedResourceMetadata: RawUtf8;
    /// the WWW-Authenticate value for a refusal, per RFC 6750
    // - aScope names what the operation needed, and the spec asks for all of it
    //   in ONE challenge: dribbling out one missing scope at a time costs a
    //   full authorization round trip per scope
    function AuthChallenge(aResult: TMcpTokenResult;
      const aScope: RawUtf8 = ''): RawUtf8;
    /// verify one Authorization header before anything is dispatched
    // - "MCP servers MUST validate access tokens before processing the
    //   request": a transport calls this alongside the preflight, never after
    // - returns mtrValid (and a filled aAuthCtx) on an open server too, so a
    //   caller does not need to special-case protection being off
    function Authorize(const aAuthorizationHeader: RawUtf8;
      out aAuthCtx: TMcpAuthContext): TMcpTokenResult;
    /// same, for a transport that already parsed the Bearer scheme itself
    // - mORMot's HTTP server extracts the token into Ctxt.AuthBearer, so
    //   re-splitting the header there would only add a second parser to keep
    //   in step with the first
    function AuthorizeToken(const aToken: RawUtf8;
      out aAuthCtx: TMcpAuthContext): TMcpTokenResult;
    /// the HTTP status that refusal reason must be answered with
    function AuthHttpStatus(aResult: TMcpTokenResult): integer;
    /// check if server is active
    function IsActive: boolean;
    /// the JSON-RPC processor, for transports that must emit protocol-level
    // errors themselves (e.g. a -32020 header mismatch, which is detected
    // before the body is ever dispatched)
    property Processor: TMcpJsonRpcProcessor read fProcessor;
    /// freshness hint (ms) for server/discover, tools/list and resources/list
    // - the spec REQUIRES a caching hint on those results; 0 (the default)
    //   means "immediately stale", which is always correct, just not cheap
    // - raise it only if the registry is effectively static for that long:
    //   there is no invalidation signal until subscriptions/listen exists
    property ListCacheTtlMs: integer
      read fListCacheTtlMs write fListCacheTtlMs;
    /// freshness hint (ms) for resources/read
    // - separate from the list TTL because resource CONTENT usually changes on
    //   a different timescale than the set of resources
    property ReadCacheTtlMs: integer
      read fReadCacheTtlMs write fReadCacheTtlMs;
    /// how deep a published tool inputSchema may nest (default 32)
    // - the spec asks implementations to bound composition keywords and $defs
    //   so a schema cannot become a denial-of-service vector against the
    //   validator on the other side; enforced once, at RegisterTool
    property SchemaMaxDepth: integer
      read fSchemaMaxDepth write fSchemaMaxDepth;
    /// how many subschema nodes a published tool inputSchema may contain
    /// (default 4096)
    property SchemaMaxNodes: integer
      read fSchemaMaxNodes write fSchemaMaxNodes;
    /// who may cache server/discover, tools/list and resources/list
    // - defaults to mcsPrivate because this server cannot know whether a host
    //   application filters tools or resources per caller. Announcing public
    //   lets a shared proxy replay one caller's list to another caller, across
    //   authorization contexts — choose it only when every caller sees the same
    //   answer. It is a caching hint either way, never an access control.
    property ListCacheScope: TMcpCacheScope
      read fListCacheScope write fListCacheScope;
    /// how many entries one page of tools/list, resources/list or prompts/list
    /// carries (default MCP_DEFAULT_PAGE_SIZE; 0 disables paging entirely)
    // - the spec leaves page size to the server and forbids clients to assume
    //   one, so this can be tuned per deployment without breaking anyone
    // - 0 means "one page, however long": honest for a small static registry,
    //   and it keeps `nextCursor` out of the response altogether
    property ListPageSize: integer
      read fListPageSize write fListPageSize;
    /// how many subscriptions/listen streams may be open at once (default 8)
    // - each open stream occupies one HTTP worker thread for its whole life
    //   (the transport drains its queue there), so an unbounded number would
    //   let a single client starve the pool and take the API down. Raise it
    //   only together with the transport's ServerThreadPoolCount.
    property MaxSubscriptions: integer
      read fMaxSubscriptions write fMaxSubscriptions;
    /// how many of those one caller may hold (default 4, 0 = no per-caller cap)
    // - the global cap alone does not stop ONE principal from taking every
    //   slot and refusing everyone else the method. Counted against
    //   TMcpAuthContext.UserID; unauthenticated callers share the '' bucket,
    //   which is the honest reading - without a verifier they cannot be told
    //   apart, so they are treated as one
    property MaxSubscriptionsPerPrincipal: integer
      read fMaxPerPrincipal write fMaxPerPrincipal;
    /// how long one stream may stay open at most, in seconds (default 3600)
    // - the token expiry check only bites when the verifier reports one, and
    //   an open server has no token at all. Without an absolute bound a stream
    //   holds its worker thread forever, and the attacker need not even
    //   authenticate. 0 disables it - only sensible with a trusted client set
    property MaxSubscriptionSeconds: integer
      read fMaxSubscriptionSeconds write fMaxSubscriptionSeconds;
    /// who may cache resources/read
    // - deliberately SEPARATE from ListCacheScope: a static tool list is a
    //   reasonable candidate for public, while resource CONTENT is exactly what
    //   the spec names as typically per-user. One shared knob would force an
    //   operator who wants a cacheable tool list to publish resource bodies too.
    property ReadCacheScope: TMcpCacheScope
      read fReadCacheScope write fReadCacheScope;
    /// plug in the deployment's token verification to protect this server
    // - authorization is OPTIONAL in MCP: leaving this nil keeps the server
    //   open, which is the right default for stdio (the spec says stdio SHOULD
    //   NOT use this at all and take credentials from the environment) and for
    //   a loopback demo. Setting it is what turns protection on — one switch,
    //   so "is this server protected?" has a single, readable answer.
    // - settable only BEFORE Start: swapping a verifier under live requests is
    //   a data race no lock can make meaningful (half the requests would run
    //   against each), and an interface read concurrent with a write can even
    //   see a refcount already dropped to zero. Auth is startup configuration.
    property TokenVerifier: IMcpTokenVerifier
      read fTokenVerifier write SetTokenVerifier;
    /// this server's canonical URI, i.e. the audience tokens must be minted for
    // - RFC 8707/9728 resource identifier, e.g. 'https://mcp.example.com/mcp':
    //   absolute, no fragment, and conventionally no trailing slash
    // - REQUIRED once TokenVerifier is set: without it there is nothing to
    //   check an audience against, and a server that cannot tell its own tokens
    //   from another service's is exactly what the audience rule exists for
    // - settable only BEFORE Start, for the same reason as TokenVerifier: a
    //   resource changed mid-flight would validate audiences against one value
    //   while the published metadata still names another
    property AuthResource: RawUtf8
      read fAuthResource write SetAuthResource;
    /// issuer URLs of the authorization servers a client may obtain a token from
    // - published in the Protected Resource Metadata; this is how a client
    //   discovers where to authenticate at all
    property AuthorizationServers: TRawUtf8DynArray
      read fAuthorizationServers write fAuthorizationServers;
    /// the scopes advertised as needed for basic functionality
    // - "intended to represent the minimal set of scopes necessary for basic
    //   functionality", with anything further requested through a step-up
    // - `offline_access` is rejected here: refresh tokens are a client concern
    //   and the spec says a protected resource SHOULD NOT ask for it
    property ScopesSupported: TRawUtf8DynArray
      read fScopesSupported write SetScopesSupported;
  end;


{ ************ Method Resolution }

/// resolve a JSON-RPC method name to the handler this server implements
// - returns mcpUnknown for anything not implemented, which a Streamable HTTP
//   transport MUST turn into 404 + -32601 (spec: Protocol Version Header)
function McpMethodFromName(const aMethod: RawUtf8): TMcpMethod;

/// read the `notifications` filter of a subscriptions/listen request
// - an absent or malformed filter yields an all-false filter: the server MUST
//   NOT send a type the client did not explicitly request
function McpParseNotificationFilter(const aParams: variant): TMcpNotificationFilter;

/// check an extension identifier against the _meta key naming rules
// - extensions are advertised in the `extensions` map of Client/ServerCapabilities
//   and their identifiers "MUST follow the _meta key naming rules, with a
//   MANDATORY prefix" — so, unlike a _meta key, a bare name is NOT valid here
// - prefix: dot-separated labels then '/', each label starting with a letter and
//   ending with a letter or digit, hyphens allowed in between
// - name: begins and ends alphanumeric, with '-', '_', '.' allowed in between
// - the rule is worth enforcing rather than trusting: an unprefixed identifier
//   collides with every other server's, and one inside the reserved
//   `io.modelcontextprotocol/` space claims to be an official extension
function McpIsValidExtensionId(const aId: RawUtf8): boolean;

/// build a notifications/progress JSON-RPC message
// - aTotal < 0 omits the optional `total` (an operation of unknown length)
// - aMessage is omitted when empty rather than sent as an empty string
function McpProgressNotification(const aProgressToken: variant;
  aProgress, aTotal: double; const aMessage: RawUtf8): RawUtf8;

/// collect the `x-mcp-header` annotations of a tool inputSchema
// - walks ONLY chains of `properties` keys, which is exactly what the spec calls
//   "statically reachable"; an annotation under `items`, a composition keyword
//   (`oneOf`/`anyOf`/`allOf`/`not`), `if`/`then`/`else` or behind a `$ref` is not
//   reachable and makes the tool definition INVALID
// - raises EMcpException on any violated constraint, naming it: an invalid
//   annotation must surface where the tool is defined, not as a client-side
//   rejection that silently removes the tool from tools/list
function McpCollectHeaderParams(const aInputSchema: variant): TMcpHeaderParamDynArray;

/// check a published JSON Schema against the 2020-12 usage rules of the spec
// - aReason names the first violation found; the result is false then
// - enforces the two rules a SERVER is responsible for, on the schemas it
//   publishes in tools/list (a client is entitled to consume them safely):
//   1. no `$ref` to a network URI. "Implementations MUST NOT automatically
//      dereference $ref values that resolve to a network URI" — publishing one
//      hands every client a fetch it must refuse, and a schema that cannot be
//      resolved "SHOULD be rejected rather than silently treated as permissive"
//   2. bounded depth and subschema count. Composition keywords (anyOf/oneOf/
//      allOf/if-then-else) and $defs "can be expensive to validate", so a schema
//      is a denial-of-service vector against every client's validator
// - deliberately does NOT restrict which KEYWORDS appear: 2026-07-28 loosened
//   inputSchema/outputSchema to allow any 2020-12 keyword, so an unknown one is
//   valid input, not an error
function McpCheckSchema(const aSchema: variant; aMaxDepth, aMaxNodes: integer;
  out aReason: RawUtf8): boolean;

/// whether aName is a legal HTTP field-name token (RFC 9110 `1*tchar`)
function McpIsHeaderToken(const aName: RawUtf8): boolean;

/// decode the `=?base64?…?=` sentinel a header value may travel in
// - returns the value unchanged when it does not carry the markers
// - the markers are CASE-SENSITIVE per spec: accepting '=?BASE64?x?=' would
//   rewrite a literal value that a client is required to send encoded
// - returns '' for an invalid Base64 text between the markers: use
//   McpTryDecodeHeaderValue to tell it from an encoded empty value
function McpDecodeHeaderValue(const aValue: RawUtf8): RawUtf8;

/// decode a header value as McpDecodeHeaderValue, checking its Base64 text
// - returns false if the value has the markers but no valid Base64 between them
// - '=?base64??=' is the empty value
function McpTryDecodeHeaderValue(const aValue: RawUtf8;
  out aDecoded: RawUtf8): boolean;

/// read one request header out of a raw CRLF-separated header block
// - aName is matched case-insensitively and MUST be passed in UPPERCASE, as
//   mORMot's FindNameValue expects
// - returns '' when the header is absent, and when it has no value: use
//   McpFindHeader where the two differ
function McpHeaderValue(const aHeaders, aName: RawUtf8): RawUtf8;

/// check if a request header was sent, and read its value
// - aName as for McpHeaderValue
// - returns true with aValue = '' for a header sent with no value
function McpFindHeader(const aHeaders, aName: RawUtf8;
  out aValue: RawUtf8): boolean;

/// parse a complete JSON document received from a client
// - like TDocVariantData.InitJson, but returns false when anything other than
//   JSON whitespace follows the value, or when the text contains a control
//   character other than TAB, LF and CR (RFC 8259: the only whitespace, and
//   control characters inside strings must be escaped)
// - InitJson only checks that the text STARTS with a valid value:
//   '{"jsonrpc":"2.0",...}garbage' would otherwise be dispatched as if the
//   garbage were not there; the parser also stops at an embedded #0 and skips
//   every #1..#31 as if it were whitespace
// - on failure aDoc is cleared, so a caller ignoring the result sees no object
// - every entry point taking a client body uses it (ParseRequest, the header
//   check, the HTTP transport), so all of them share one notion of "valid"
// - custom variants are never tried (dvoJsonParseDoNotTryCustomVariants is
//   always added): wire JSON stays JSON - with mORMot's BSON unit linked, an
//   object like {"$oid":"..."} would otherwise become a BSON value and stop
//   being an object, e.g. a valid tools/call `arguments`
function McpInitJsonComplete(var aDoc: TDocVariantData; const aJson: RawUtf8;
  aOptions: TDocVariantOptions): boolean;

/// true if aId may be a JSON-RPC request id under MCP: a string or an integer
// - "Requests MUST include a string or integer ID", and "Unlike base JSON-RPC,
//   the ID MUST NOT be null" (basic/index): null, booleans, fractions, objects
//   and arrays are refused. So is a whole number written as 1.0: echoing it
//   back as 1 could keep a client from matching the response to its request.
function McpIsValidRequestId(const aId: variant): boolean;

/// the JSON-RPC error for a body McpInitJsonComplete refused as an object
// - JSONRPC_INVALID_REQUEST (-32600) when aJson is valid JSON after all, just
//   not an object: a scalar such as 42 or "text" - InitJsonInPlace only builds
//   objects and arrays, so its failure alone does not prove the text invalid
// - JSONRPC_PARSE_ERROR (-32700) otherwise: truncated, trailing data, a raw
//   control character (JSON-RPC 2.0 §5.1)
// - known limit: mORMot's IsValidJson guesses numbers and escapes, so a body
//   like `1e` or `"\q"` is answered with -32600 instead of -32700. Both are
//   HTTP 400 and neither is dispatched; only the code is less precise
function McpJsonFailureCode(const aJson: RawUtf8): integer;

/// validate the standard MCP request headers against the request body
// - checks MCP-Protocol-Version, Mcp-Method, Mcp-Name and the tool's own
//   Mcp-Param-<Name> mirrors; on failure aErrorMsg names the offending header
//   and the caller answers -32020 (MCP_ERROR_HEADER_MISMATCH) with HTTP 400
// - the headers exist so an intermediary can route, rate-limit or authorize
//   WITHOUT parsing the body. That only holds if the two cannot disagree: a
//   proxy acting on Mcp-Param-Region while the server executes another region
//   is precisely the split source of truth -32020 was introduced to prevent
// - aServer supplies the tool registry the Mcp-Param-* mirrors are derived
//   from; nil skips that part (a caller with no tools cannot mirror anything)
// - lives here, not in the HTTP transport, because every MCP entry point owes
//   the client the same check — a server mounted as a route on a foreign HTTP
//   host would otherwise accept header/body pairs the transport rejects
function McpValidateRequestHeaders(const aHeaders, aBody: RawUtf8;
  aServer: TMcpServer; out aErrorMsg: RawUtf8): boolean;

/// match a concrete URI against an RFC 6570 URI template
// - on success aVars is an object mapping each `{name}` to the text it captured,
//   percent-decoded; on failure it is void and the result is false
// - SIMPLE STRING EXPANSION ONLY (RFC 6570 level 1, `{var}`). The operator
//   forms — `{+var}` `{#var}` `{.var}` `{/var}` `{;var}` `{?var}` `{&var}` and
//   the `{var*}`/`{var:3}` modifiers — are NOT matched and make the template
//   unmatchable rather than half-understood: guessing at an operator would
//   resolve a URI to the wrong resource, which is worse than not resolving it
// - a variable must capture at least one character, so `file:///{path}` does
//   NOT match the bare `file:///`
// - a variable captures GREEDILY up to the literal that follows it, and the
//   last one takes the rest of the URI — reserved characters included. Strict
//   RFC 6570 would percent-encode a '/' on expansion and could reject it here,
//   but that would stop the most common template of all, `file:///{path}`, from
//   matching any real file URI. The cost is that `db://{t}/rows/{id}` also
//   matches `db://users/rows/42/x` with id='42/x'; a handler must validate what
//   it is handed, which it has to do with any client input anyway
function McpMatchUriTemplate(const aTemplate, aUri: RawUtf8;
  out aVars: variant): boolean;

/// whether the client declared support for an extension on THIS request
// - reads _meta.clientCapabilities.extensions, which is per-request: there is no
//   handshake to remember, so a handler must re-check on every call
// - "If one party supports an extension but the other does not, the supporting
//   party MUST either revert to core protocol behavior or reject the request"
function McpClientSupportsExtension(const aClientCapabilities: variant;
  const aId: RawUtf8): boolean;


{ ************ Client-side Request Metadata Helper }

/// build the per-request `_meta` object every client request MUST carry
// - since 2026-07-28 there is no handshake: protocol version and client
//   capabilities travel with each individual request
// - aClientName/aClientVersion are optional (clientInfo is a SHOULD, and is
//   explicitly display/logging only — never a security input)
function McpRequestMeta(const aClientName: RawUtf8 = '';
  const aClientVersion: RawUtf8 = ''): variant;

/// wrap params with the mandatory `_meta`, ready to be put into a request
// - pass the handler params (may be a void variant for parameterless RPCs)
function McpRequestParams(const aParams: variant;
  const aClientName: RawUtf8 = ''; const aClientVersion: RawUtf8 = ''): variant;


{ ************ Response Builder Helper }

type
  /// Helper to build MCP tool responses with content array
  TMcpResponseBuilder = class
  private
    fContent: TDocVariantData;
    fIsError: boolean;
  public
    /// initialize builder
    constructor Create;
    /// add text content block
    function AddText(const aText: RawUtf8): TMcpResponseBuilder;
    /// add base64-encoded file content
    function AddFile(const aFilePath: RawUtf8; const aFileName: RawUtf8 = ''): TMcpResponseBuilder;
    /// flag the result as a tool error - Build then adds "isError": true
    // - a failure the model can react to (bad input, nothing to read, a tool
    // that refused) belongs INSIDE a normal result, not into a JSON-RPC error
    // (docs/specs/mcp-2026-07-28/server/tools.mdx, "Error Handling")
    function SetError(aIsError: boolean = true): TMcpResponseBuilder;
    /// build final response as variant
    function Build: variant;
  end;


implementation


{ ************ Multi Round-Trip Request State }

constructor EMcpInputRequired.Create(const aInputRequests: variant;
  const aRequestState: RawUtf8);
begin
  // The message is diagnostic only: this exception never reaches a client as an
  // error, the server converts it into an InputRequiredResult.
  inherited CreateU('MCP handler requires additional input');
  fInputRequests := aInputRequests;
  fRequestState := aRequestState;
end;

constructor EMcpInsufficientScope.CreateScope(const aScope: RawUtf8);
begin
  CreateUtf8('This operation requires the scope(s): %', [aScope]);
  fScope := aScope;
end;

constructor EMcpInputCapabilityMissing.CreateCapability(
  const aCapability, aForMethod: RawUtf8);
begin
  CreateUtf8('The client did not declare the "%" capability that % requires',
    [aCapability, aForMethod]);
  AddRawUtf8(fCapabilities, aCapability);
end;

function McpResourceMetadataPath(const aResource: RawUtf8): RawUtf8;
var
  p: PUtf8Char;
  slash: PtrInt;
begin
  result := MCP_WELL_KNOWN_RESOURCE;
  // find the '/' that ends the authority: skip 'scheme://' first, or a host
  // containing no slash at all would make us treat the scheme's own '//' as
  // the path
  p := pointer(aResource);
  if p = nil then
    exit;
  slash := PosEx('://', aResource);
  if slash = 0 then
    exit; // not an absolute URI: nothing to split, keep the root form
  slash := PosEx('/', aResource, slash + 3);
  if slash = 0 then
    exit; // no path component — the metadata lives at the root
  // insert, do NOT append: the path of the resource becomes a SUFFIX of the
  // well-known path (RFC 9728 §3.1, same construction as RFC 8414)
  result := MCP_WELL_KNOWN_RESOURCE + copy(aResource, slash, maxInt);
  // a trailing slash on the resource would produce a doubled one here
  while (length(result) > 1) and
        (result[length(result)] = '/') do
    SetLength(result, length(result) - 1);
end;

function McpResourceMetadataUrl(const aResource: RawUtf8): RawUtf8;
var
  slash: PtrInt;
begin
  result := aResource;
  if result = '' then
    exit;
  slash := PosEx('://', aResource);
  if slash = 0 then
    // Not an absolute URI — which the spec calls invalid ("mcp.example.com
    // (missing scheme)"). A well-known URL is an ORIGIN plus a path, and there
    // is no origin to be had here, so the honest answer is none at all.
    //
    // The previous behaviour appended the suffix to the bare string, which made
    // this function disagree with McpResourceMetadataPath: a transport routed
    // `/.well-known/oauth-protected-resource` while the challenge advertised
    // `host/api/v1/mcp/.well-known/oauth-protected-resource`. Two functions that
    // exist to name ONE location must never answer differently — a caller has no
    // way to tell which of them is lying.
  begin
    result := '';
    exit;
  end;
  slash := PosEx('/', aResource, slash + 3);
  if slash = 0 then
    result := aResource // scheme://host, no path
  else
    result := copy(aResource, 1, slash - 1); // strip the path, keep the origin
  result := result + McpResourceMetadataPath(aResource);
end;

function McpScopeSatisfied(const aGranted: TRawUtf8DynArray;
  const aRequired: RawUtf8; aHierarchical: boolean): boolean;
var
  i, n: PtrInt;
begin
  result := true;
  if aRequired = '' then
    exit; // the operation asks for nothing
  result := false;
  for i := 0 to high(aGranted) do
  begin
    n := length(aGranted[i]);
    if n = 0 then
      continue;
    if aGranted[i] = aRequired then
    begin
      result := true;
      exit;
    end;
    // a broader scope implies the narrower ones BELOW it: the granted string
    // must be a prefix of the required one AND end exactly on a ':' boundary,
    // or `file` would silently cover `files:write`
    if aHierarchical and
       (length(aRequired) > n) and
       (aRequired[n + 1] = ':') and
       CompareMem(pointer(aGranted[i]), pointer(aRequired), n) then
    begin
      result := true;
      exit;
    end;
  end;
end;

function McpBearerToken(const aAuthorizationHeader: RawUtf8): RawUtf8;
var
  p: PUtf8Char;
begin
  result := '';
  p := pointer(aAuthorizationHeader);
  if p = nil then
    exit;
  while p^ = ' ' do
    inc(p);
  // RFC 7235: the scheme is case-insensitive ("bearer" is as valid as "Bearer")
  if not IdemPChar(p, 'BEARER ') then
    exit;
  inc(p, 7);
  while p^ = ' ' do
    inc(p);
  FastSetString(result, p, StrLen(p));
  // a lone "Bearer" with no token is a missing token, not an empty one
  TrimSelf(result);
end;

function McpHttpStatus(const aResponseJson: RawUtf8): integer;
var
  doc: TDocVariantData;
  err: PDocVariantData;
  code: Int64;
begin
  result := HTTP_MCP_SUCCESS;
  if aResponseJson = '' then
    exit; // a notification: the transport decides (202), not the payload
  doc.InitJson(aResponseJson, JSON_FAST);
  if not doc.GetAsDocVariant('error', err) or
     not VariantToInt64(err^.GetValueOrDefault('code', 0), code) then
    exit;
  case code of
    MCP_ERROR_HEADER_MISMATCH,
    MCP_ERROR_MISSING_CLIENT_CAPABILITY,
    MCP_ERROR_UNSUPPORTED_PROTOCOL_VERSION,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_PARSE_ERROR:
      result := HTTP_MCP_BAD_REQUEST;
    JSONRPC_METHOD_NOT_FOUND:
      result := HTTP_MCP_NOT_FOUND;
  end;
  // deliberately NOT -32602/-32603: those are ordinary application outcomes
  // (unknown tool, handler failure) and the spec pins no status to them. Only
  // the codes it names get a status of their own.
end;

function McpInputRequest(const aMethod: RawUtf8; const aParams: variant): variant;
var
  i: PtrInt;
begin
  // params of a JSON-RPC request is an object (none of the three allowed
  // requests takes positional params). Letting a null or a scalar through
  // would have this server emit a message its own parser rejects.
  if not _Safe(aParams)^.IsObject then
    raise EMcpException.CreateUtf8(
      'inputRequests params for % must be a JSON object', [aMethod]);
  for i := 0 to high(MCP_INPUT_METHODS) do
    if MCP_INPUT_METHODS[i] = aMethod then
    begin
      result := _ObjFast(['method', aMethod, 'params', aParams]);
      exit;
    end;
  // fail here, at the point of the typo, rather than shipping a request object
  // no client can dispatch
  raise EMcpException.CreateUtf8(
    '% is not a valid inputRequests method: MCP allows only %, % and %',
    [aMethod, MCP_INPUT_ELICITATION, MCP_INPUT_SAMPLING, MCP_INPUT_ROOTS]);
end;

function McpRequestCursor(const aParams: variant; out aCursor: RawUtf8): boolean;
var
  doc: PDocVariantData;
  i: PtrInt;
begin
  aCursor := '';
  result := false;
  doc := _Safe(aParams);
  if not doc^.IsObject then
    exit;
  // GetValueIndex, not a value test: `cursor: ""` IS a cursor ("an empty string
  // is a valid cursor and thus MUST NOT be treated as the end of results"), and
  // asking VarIsVoid or comparing to '' would collapse it into "absent".
  i := doc^.GetValueIndex(MCP_PARAM_CURSOR);
  if i < 0 then
    exit;
  result := true;
  VariantToUtf8(doc^.Values[i], aCursor);
end;

const
  /// prefix inside the encoded cursor, so a token from somewhere else (or a
  /// hand-built one) fails to decode instead of landing on a plausible position
  MCP_CURSOR_MARK = 'n:';

function McpEncodeCursor(const aAfterName: RawUtf8): RawUtf8;
begin
  result := BinToBase64uri(MCP_CURSOR_MARK + aAfterName);
end;

function McpDecodeCursor(const aCursor: RawUtf8; out aAfterName: RawUtf8): boolean;
var
  plain: RawByteString;
begin
  aAfterName := '';
  // "an empty string is a valid cursor": it names no position, so the page
  // starts at the beginning — the same place an absent cursor starts.
  if aCursor = '' then
  begin
    result := true;
    exit;
  end;
  plain := Base64uriToBin(aCursor);
  // Base64uriToBin returns '' on anything it cannot decode; combined with the
  // marker check below, a forged or truncated token is rejected rather than
  // quietly restarting the list from the top (which would loop a client
  // forever over page one).
  // Exact comparison, NOT IdemPChar: that one is case-insensitive and needs its
  // pattern in uppercase, so a lowercase marker would never match — and a
  // marker that tolerates case is a weaker fence than one that does not.
  result := (length(plain) >= length(MCP_CURSOR_MARK)) and
            CompareMemFixed(pointer(plain), PAnsiChar(MCP_CURSOR_MARK),
              length(MCP_CURSOR_MARK));
  if not result then
    exit;
  aAfterName := copy(plain, length(MCP_CURSOR_MARK) + 1, maxInt);
  // The keyset comparison is StrComp, which stops at the first #0. A cursor
  // carrying an embedded null would therefore be accepted here but compared
  // only up to that byte — a "valid" token silently producing the wrong window.
  // Names never contain #0, so such a cursor is not one of ours.
  if PosExChar(#0, aAfterName) <> 0 then
  begin
    aAfterName := '';
    result := false;
  end;
end;

procedure McpPageRange(const aNames: TRawUtf8DynArray; const aCursor: RawUtf8;
  aHasCursor: boolean; aPageSize: integer;
  out aFirst, aLast: PtrInt; out aNextCursor: RawUtf8);
var
  after: RawUtf8;
  n: PtrInt;
begin
  aNextCursor := '';
  n := length(aNames);
  aFirst := 0;
  aLast := n - 1;
  if aHasCursor then
  begin
    if not McpDecodeCursor(aCursor, after) then
      raise EMcpInvalidParams.CreateU('invalid cursor');
    // An empty position names nothing, so it skips nothing — this is what makes
    // `cursor: ""` genuinely equivalent to sending no cursor at all. Without the
    // guard, StrComp(nil, nil) returns 0 and the `<= 0` test would swallow an
    // entry whose own name is empty.
    if after <> '' then
      // Keyset: skip everything up to and including the named entry. Comparing
      // by NAME (not by a remembered index) is what survives a registry change
      // between two pages — an entry inserted before the cursor cannot shift the
      // window and make us skip an unseen one.
      while (aFirst < n) and
            (StrComp(pointer(aNames[aFirst]), pointer(after)) <= 0) do
        inc(aFirst);
  end;
  // <= 0 covers both "paging off" (0) and a nonsensical negative: neither can
  // mean a page size, and refusing to page is the harmless reading of both.
  if aPageSize > 0 then
    if aLast - aFirst + 1 > aPageSize then
    begin
      aLast := aFirst + aPageSize - 1;
      // Only NOW is there a further page — emitting a cursor on the last page
      // would keep a client asking for an empty one forever.
      aNextCursor := McpEncodeCursor(aNames[aLast]);
    end;
  // an exhausted list yields an empty range (aFirst > aLast), which the callers
  // render as an empty array — not as an error: a cursor pointing past the end
  // is a race with a shrinking registry, not a client mistake
end;


{ TMcpRequestStateCodec }

const
  /// shortest secret we accept, in bytes
  // - HMAC-SHA256 with a key shorter than this is not meaningfully unguessable,
  //   and the whole point of the envelope is that a client cannot forge one
  MCP_REQUEST_STATE_MIN_SECRET = 32;

constructor TMcpRequestStateCodec.Create(const aSecret: RawByteString;
  aTtlSec: integer);
begin
  inherited Create;
  if length(aSecret) < MCP_REQUEST_STATE_MIN_SECRET then
    raise EMcpException.CreateUtf8(
      'TMcpRequestStateCodec needs a secret of at least % bytes, got %',
      [MCP_REQUEST_STATE_MIN_SECRET, length(aSecret)]);
  if aTtlSec <= 0 then
    raise EMcpException.CreateUtf8(
      'TMcpRequestStateCodec needs a positive TTL, got %', [aTtlSec]);
  fSecret := aSecret;
  fTtlSec := aTtlSec;
end;

function TMcpRequestStateCodec.Mac(const aPayload: RawByteString): TSha256Digest;
begin
  HmacSha256(fSecret, aPayload, result);
end;

function TMcpRequestStateCodec.Encode(const aState: variant;
  const aPrincipal, aBinding: RawUtf8): RawUtf8;
var
  payload: RawByteString;
begin
  // Everything the spec asks to verify on receipt travels INSIDE the signed
  // payload: the principal it was issued to, the request it belongs to, and
  // the moment it stops being acceptable. Signing the envelope rather than
  // just the state is what makes those three unforgeable.
  payload := ToUtf8(_ObjFast([
    'p', aPrincipal,
    'b', aBinding,
    'e', UnixTimeUtc + fTtlSec,
    's', aState]));
  result := BinToBase64uri(payload) + '.' + BinToBase64uri(Mac(payload));
end;

function TMcpRequestStateCodec.Decode(const aRequestState, aPrincipal,
  aBinding: RawUtf8; out aState: variant): boolean;
var
  dot: PtrInt;
  payload, sig: RawByteString;
  doc: TDocVariantData;
  expected: TSha256Digest;
begin
  result := false;
  VarClear(aState);
  dot := PosExChar('.', aRequestState);
  if dot <= 1 then
    exit;
  payload := Base64uriToBin(copy(aRequestState, 1, dot - 1));
  sig := Base64uriToBin(copy(aRequestState, dot + 1, maxInt));
  if (payload = '') or
     (length(sig) <> SizeOf(expected)) then
    exit;

  // Verify BEFORE parsing: a forged payload must never reach the JSON parser,
  // let alone the handler. IsEqual is the constant-time compare — a byte-wise
  // one would leak how much of a guessed signature was right.
  expected := Mac(payload);
  if not IsEqual(PSha256Digest(pointer(sig))^, expected) then
    exit;

  doc.InitJson(RawUtf8(payload), JSON_FAST);
  if not doc.IsObject then
    exit;
  // Bind checks are separate from the signature: a blob can be perfectly
  // authentic and still be replayed by another user, onto another call, or
  // after it should have lapsed.
  if (doc.U['p'] <> aPrincipal) or
     (doc.U['b'] <> aBinding) or
     (doc.I['e'] <= UnixTimeUtc) then
    exit;
  aState := doc.GetValueOrDefault('s', Null);
  result := true;
end;


{ ************ TMcpSchemaGenerator Implementation }

class function TMcpSchemaGenerator.JsonTypeOf(aRtti: TRttiCustom): RawUtf8;
begin
  if aRtti = nil then
  begin
    result := 'string';
    exit;
  end;
  // a char is serialized as a one-character string, although mORMot files it
  // under ptByte/ptWord - publishing 'integer' would describe the wrong form
  if aRtti.Kind in [rkChar, rkWChar] then
  begin
    result := 'string';
    exit;
  end;
  // RawJson takes ANY JSON value; '' means "publish no type constraint"
  if aRtti.Parser = ptRawJson then
  begin
    result := '';
    exit;
  end;
  case aRtti.Parser of
    ptBoolean:
      result := 'boolean';
    ptByte, ptCardinal, ptInt64, ptInteger, ptQWord, ptWord, ptOrm:
      result := 'integer';
    ptCurrency, ptDouble, ptExtended, ptSingle, ptUnixTime, ptUnixMSTime:
      result := 'number';
    ptRawByteString, ptRawUtf8, ptString, ptSynUnicode,
    ptUnicodeString, ptWideString, ptWinAnsi, ptGuid, ptHash128, ptHash256,
    ptHash512, ptTimeLog, ptPUtf8Char, ptEnumeration,
    ptDateTime, ptDateTimeMS: // ISO 8601 text, as mORMot writes them
      result := 'string';
    ptSet, ptArray, ptDynArray:
      result := 'array';
    ptRecord, ptClass, ptInterface:
      result := 'object';
    ptVariant, ptCustom:
      result := 'object';
  else
    result := 'string';
  end;
end;

class function TMcpSchemaGenerator.IntegerRange(aRtti: TRttiCustom;
  out aMin, aMax: Int64): boolean;
begin
  result := false;
  aMin := 0;
  aMax := 0;
  if aRtti = nil then
    exit;
  if aRtti.Parser = ptQWord then
  begin
    // the JSON parser hands over at most an Int64, so that is the reachable top
    aMax := High(Int64);
    result := true;
    exit;
  end;
  if aRtti.Kind <> rkInteger then
    exit; // Int64/ptOrm: the full Int64 range, nothing narrower to enforce
  result := true;
  case aRtti.Cache.RttiOrd of
    roSByte, roSWord:
      // ShortInt/SmallInt: mORMot loads them unsigned (see ArgumentTypeError) -
      // a published negative minimum would promise what the loader cannot keep
      result := false;
    roUByte:
      aMax := 255;
    roUWord:
      aMax := 65535;
    roSLong:
      begin
        aMin := Low(integer); // not -2147483648: Delphi 7 negates a literal
        aMax := High(integer); // 2147483648 and reports an overflow
      end;
    roULong:
      aMax := 4294967295;
  else
    result := false; // 64-bit ordinal kinds of newer FPC RTTI: nothing narrower
  end;
end;

class function TMcpSchemaGenerator.ArgumentTypeError(aRtti: TRttiCustom;
  const aValue: variant; aOptional: boolean): RawUtf8;
type
  TJudged = (jNone, jInteger, jBoolean, jString, jNumber, jCurrency, jDate);
var
  info: PRttiInfo;
  judged: TJudged;
  vt: cardinal;
  i64, lo, hi: Int64;
  text: RawUtf8;
  date: TDateTime;

  function IsIntVType(v: cardinal): boolean;
  begin
    case v of
      varShortInt, varSmallint, varInteger, varInt64, varByte, varWord, varLongWord:
        result := true;
    else
      result := false;
    end;
  end;

  function IsFloatVType(v: cardinal): boolean;
  begin
    case v of
      varSingle, varDouble, varCurrency:
        result := true;
    else
      result := false;
    end;
  end;

begin
  result := '';
  if aRtti = nil then
    exit;
  info := aRtti.Info;
  if (info = TypeInfo(Integer)) or
     (info = TypeInfo(Cardinal)) or
     (info = TypeInfo(Int64)) or
     (info = TypeInfo(QWord)) or
     (info = TypeInfo(Byte)) or
     (info = TypeInfo(Word)) then
    judged := jInteger
  else if info = TypeInfo(Boolean) then
    judged := jBoolean
  else if (info = TypeInfo(RawUtf8)) or
          (info = TypeInfo(string)) or
          {$ifdef HASVARUSTRING}
          (info = TypeInfo(UnicodeString)) or
          {$endif HASVARUSTRING}
          (info = TypeInfo(WideString)) then
    judged := jString
  else if (info = TypeInfo(Double)) or
          (info = TypeInfo(Single)) then
    judged := jNumber
  else if info = TypeInfo(Currency) then
    judged := jCurrency
  else if (info = TypeInfo(TDateTime)) or
          (info = TypeInfo(TDateTimeMS)) or
          (info = TypeInfo(TDate)) then
    judged := jDate
  else
    exit; // a type of its own: RecordLoadJson decides (see the declaration)
  vt := TVarData(aValue).VType;
  if (vt = varNull) or
     (vt = varEmpty) then
  begin
    if not aOptional then
      result := 'a value, not null';
    exit;
  end;
  case judged of
    jInteger:
      begin
        if IsIntVType(vt) then
          VariantToInt64(aValue, i64)
        else if (vt = varCurrency) and
                (TVarData(aValue).VInt64 mod 10000 = 0) then
          // Currency is an Int64 scaled by 10000: exact, no rounding on the way
          i64 := TVarData(aValue).VInt64 div 10000
        else if (vt = varWord64) and
                (info = TypeInfo(QWord)) then
          exit // above High(Int64): only an unsigned 64-bit field can take it
        else
        begin
          result := 'an integer';
          exit;
        end;
        if IntegerRange(aRtti, lo, hi) and
           ((i64 < lo) or
            (i64 > hi)) then
          result := FormatUtf8('an integer in [%, %]', [lo, hi]);
      end;
    jBoolean:
      if vt <> varBoolean then
        result := 'a boolean';
    jString:
      if (vt <> varString) and
         (vt <> varOleStr)
         {$ifdef HASVARUSTRING} and (vt <> varUString){$endif} then
        result := 'a string';
    jNumber:
      // arguments from ParseRequest are read with _JsonFastFloat, so there a
      // JSON number arrives as a number and a string IS a string. (A caller
      // invoking Execute directly with a variant parsed WITHOUT the float
      // option would see such a number as text and get it refused.)
      if not (IsIntVType(vt) or
              IsFloatVType(vt)) then
        result := 'a number';
    jCurrency:
      // only what is exact as Currency: a Double (1e-5, 1E15) would be written
      // back in exponent form and read by StrToCurr64 up to its leading part -
      // the same trap as for integers
      if not (IsIntVType(vt) or
              (vt = varCurrency)) then
        result := 'a number with at most four decimals'
      else if IsIntVType(vt) then
      begin
        // an integer beyond the Currency range would overflow when the loader
        // scales it by 10000 (StrToCurr64) - a different, even negative, value
        VariantToInt64(aValue, i64);
        if (i64 > 922337203685477) or
           (i64 < -922337203685477) then
          result := 'a number within the Currency range';
      end;
    jDate:
      if not (IsIntVType(vt) or
              IsFloatVType(vt)) then
      begin
        // read by the very parsers of the loader: the one for TDate wants a
        // full date, the other one takes '2026-12' as well
        date := 0;
        if vt <> varBoolean then
        begin
          VariantToUtf8(aValue, text);
          if info = TypeInfo(TDate) then
            Iso8601ToDatePUtf8CharVar(pointer(text), length(text), TDate(date))
          else
            Iso8601ToDateTimePUtf8CharVar(pointer(text), length(text), date);
        end;
        // '' is how mORMot may write a void date
        if (vt = varBoolean) or
           ((text <> '') and
            (date = 0)) then
          if info = TypeInfo(TDate) then
            result := 'an ISO 8601 date'
          else
            result := 'an ISO 8601 date and time';
      end;
  end;
end;

// whether the schema describes the items of this array: TMcpRecordTool checks the
// arguments with the same two functions, so it enforces what is published
function SchemaHasItems(aRtti: TRttiCustom; aDepth: integer): boolean;
begin
  result := (aRtti <> nil) and
            (aRtti.Parser in [ptArray, ptDynArray]) and
            (aRtti.ArrayRtti <> nil) and
            (aRtti.JsonReader.Code = nil) and // a form of its own: nothing to tell
            not (aRtti.ArrayRtti.Parser in [ptVariant, ptCustom]) and // any value
            (aDepth < MCP_SCHEMA_MAX_DEPTH);
end;

// whether the schema describes the fields of this nested record
function SchemaHasFields(aRtti: TRttiCustom; aDepth: integer): boolean;
begin
  result := (aRtti <> nil) and
            (aRtti.Parser = ptRecord) and
            (aRtti.Props.Count <> 0) and
            (aRtti.JsonReader.Code = nil) and
            (aDepth < MCP_SCHEMA_MAX_DEPTH);
end;

// aPath is what MarkOptional() names the value, with no array index
procedure SchemaAddFields(aRtti: TRttiCustom; const aPath: RawUtf8;
  const aOptional: TRawUtf8DynArray; aToolInput: boolean; aDepth: integer;
  var aNode: TDocVariantData); forward;

// complete aNode, a void object, with the schema of one value
procedure SchemaAddValue(aRtti: TRttiCustom; const aPath: RawUtf8;
  const aOptional: TRawUtf8DynArray; aToolInput: boolean; aDepth: integer;
  var aNode: TDocVariantData);
var
  jsonType: RawUtf8;
  lo, hi: Int64;
  items: TDocVariantData;
begin
  // Determine JSON type from RTTI ('' = any JSON value, e.g. RawJson)
  jsonType := TMcpSchemaGenerator.JsonTypeOf(aRtti);
  if aToolInput then
  begin
    if (aRtti <> nil) and
       (aRtti.Parser = ptVariant) then
      jsonType := ''; // as RawJson: a variant takes any JSON value
  end
  else if jsonType = '' then
    jsonType := 'string'; // structured output: see the declaration
  if jsonType = '' then
    exit;
  aNode.AddValue('type', jsonType);
  if aRtti = nil then
    exit;
  // the bound TMcpRecordTool enforces (ArgumentTypeError), published so a client
  // learns it from the schema instead of from a refused call - tool input only
  if aToolInput and
     (jsonType = 'integer') and
     TMcpSchemaGenerator.IntegerRange(aRtti, lo, hi) then
  begin
    aNode.AddValue('minimum', lo);
    aNode.AddValue('maximum', hi);
  end;
  case aRtti.Parser of
    ptDateTime, ptDateTimeMS, ptTimeLog:
      if aRtti.Info = TypeInfo(TDate) then
        aNode.AddValue('description', 'ISO 8601 date, e.g. 2026-01-31')
      else
        aNode.AddValue('description', 'ISO 8601 date and time, ' +
          'without time zone, e.g. 2026-01-31T14:30:00');
    ptSet:
      // the names of the elements, which the loader takes beside the ordinal
      aNode.AddValue('items', _ObjFast(['type', 'string']));
    ptArray, ptDynArray:
      if SchemaHasItems(aRtti, aDepth) then
      begin
        items.InitObject([], JSON_FAST);
        SchemaAddValue(aRtti.ArrayRtti, aPath, aOptional, aToolInput,
          aDepth + 1, items);
        aNode.AddValue('items', variant(items));
      end;
    ptRecord:
      if SchemaHasFields(aRtti, aDepth) then
        SchemaAddFields(aRtti, aPath + '.', aOptional, aToolInput,
          aDepth + 1, aNode);
  end;
end;

// add the "properties" of a record to aNode, and its "required" fields
procedure SchemaAddFields(aRtti: TRttiCustom; const aPath: RawUtf8;
  const aOptional: TRawUtf8DynArray; aToolInput: boolean; aDepth: integer;
  var aNode: TDocVariantData);
var
  prop: PRttiCustomProp;
  props, required, one: TDocVariantData;
  propName: RawUtf8;
  i: PtrInt;
begin
  props.InitObject([], JSON_FAST);
  required.InitArray([], JSON_FAST);
  for i := 0 to aRtti.Props.Count - 1 do
  begin
    prop := @aRtti.Props.List[i];
    if prop^.Name = '' then
      continue;
    one.InitObject([], JSON_FAST);
    propName := LowerCaseU(prop^.Name);
    SchemaAddValue(prop^.Value, aPath + propName, aOptional, aToolInput,
      aDepth, one);
    props.AddValue(propName, variant(one));
    // release our reference before the next InitObject: Init* nils VName/VValue
    // without freeing them, so every field leaked its predecessor's arrays - on
    // every tools/list, tools/call and header check of a typed tool (issue #2).
    // AFTER the AddValue, not before the Init: on the first pass the record is
    // not initialized yet, and Clear on stack garbage raises under Delphi.
    one.Clear;
    // Required unless the tool declared it optional. RTTI carries no such
    // marker, and listing everything was a contract this code did not keep:
    // a client validating against the schema (which the spec tells it to do)
    // rejected calls the server would have accepted happily.
    if FindPropName(aOptional, aPath + propName) < 0 then
      required.AddItem(propName);
  end;
  aNode.AddValue('properties', variant(props));
  if required.Count > 0 then
    aNode.AddValue('required', variant(required));
end;

class function TMcpSchemaGenerator.GenerateSchema(aTypeInfo: PRttiInfo;
  const aOptional: TRawUtf8DynArray; aToolInput: boolean): variant;
var
  rc: TRttiCustom;
  schema: TDocVariantData;
begin
  schema.InitObject(['type', 'object'], JSON_FAST);
  rc := nil;
  if aTypeInfo <> nil then
    rc := Rtti.RegisterType(aTypeInfo);
  if rc <> nil then
    SchemaAddFields(rc, '', aOptional, aToolInput, 0, schema);
  result := variant(schema);
end;


{ ************ TMcpJsonRpcProcessor Implementation }

constructor TMcpJsonRpcProcessor.Create(const aServerName, aServerVersion: RawUtf8);
begin
  inherited Create;
  fServerName := aServerName;
  fServerVersion := aServerVersion;
  fAdvertiseListNotifications := true;
end;

function TMcpJsonRpcProcessor.CreateResponse(const aRequestId: variant): variant;
var
  doc: TDocVariantData;
begin
  doc.InitObject(['jsonrpc', '2.0'], JSON_FAST);
  doc.AddValue('id', aRequestId);
  result := variant(doc);
end;

function TMcpJsonRpcProcessor.CreateErrorResponse(const aRequestId: variant;
  aErrorCode: integer; const aErrorMsg: RawUtf8; const aData: variant): variant;
var
  doc, errorObj: TDocVariantData;
begin
  doc.InitObject(['jsonrpc', '2.0'], JSON_FAST);
  doc.AddValue('id', aRequestId);

  errorObj.InitObject(['code', aErrorCode, 'message', aErrorMsg], JSON_FAST);
  // `data` is optional per JSON-RPC; only emit it when a caller supplied one,
  // so an ordinary error stays a two-field object as before
  if not VarIsVoid(aData) then
    errorObj.AddValue('data', aData);
  doc.AddValue('error', variant(errorObj));

  result := variant(doc);
end;

function TMcpJsonRpcProcessor.ParseRequest(const aJson: RawUtf8;
  out aMethod: RawUtf8; out aParams: variant; out aRequestId: variant): boolean;
begin
  result := ParseRequestEx(aJson, aMethod, aParams, aRequestId) = mrpValid;
end;

function TMcpJsonRpcProcessor.ParseRequestEx(const aJson: RawUtf8;
  out aMethod: RawUtf8; out aParams: variant;
  out aRequestId: variant): TMcpRequestParse;
var
  doc: PDocVariantData;
  request: variant;
  jsonrpc: RawUtf8;
  paramsIdx, idIdx: PtrInt;
begin
  result := mrpParseError;
  aMethod := '';
  aParams := Null;
  aRequestId := Null;

  // Parse JSON (invalid JSON or trailing data -> rejected below)
  // JSON_FAST_FLOAT, like every other entry point taking foreign JSON: the
  // default options keep floats in currency and store what they cannot hold as
  // TEXT, so a tool argument of 0.12345678 would be passed on as the STRING
  // "0.12345678". A typed tool recovers (RecordLoadJson is tolerant and
  // converts through mORMot's own, locale-independent parser), but one that
  // reads the raw variant - or echoes it into structuredContent - sees a
  // string where its own published schema says number.
  // Complete parse: trailing data after the object makes the whole body
  // invalid instead of being silently ignored (McpInitJsonComplete)
  if not McpInitJsonComplete(TDocVariantData(request), aJson, JSON_FAST_FLOAT) then
  begin
    // not JSON at all: -32700, not -32600 (JSON-RPC 2.0 §5.1) - but a valid
    // scalar (42, "text") fails here as well, and is merely no request
    if McpJsonFailureCode(aJson) = JSONRPC_INVALID_REQUEST then
      result := mrpInvalidRequest;
    exit;
  end;
  result := mrpInvalidRequest;
  doc := _Safe(request);
  if not doc.IsObject then
    exit;

  // JSON-RPC 2.0 envelope: the spec REQUIRES "jsonrpc":"2.0". Reject anything else
  // (missing / wrong version) so a malformed/foreign payload cannot be dispatched.
  if not doc.GetAsRawUtf8('jsonrpc', jsonrpc) or (jsonrpc <> '2.0') then
    exit;

  // Extract method (required, must be a string)
  if not doc.GetAsRawUtf8('method', aMethod) then
    exit;

  // Extract params (optional): if present it MUST be a structured value
  // (object or array) per the spec — a scalar params is a malformed request.
  paramsIdx := doc.GetValueIndex('params');
  if paramsIdx >= 0 then
  begin
    aParams := doc.Values[paramsIdx];
    if not (_Safe(aParams)^.IsObject or _Safe(aParams)^.IsArray) then
      exit;
  end
  else
    aParams := Null;

  // Extract id: absent => notification. When present it MUST be a string or an
  // integer, and MUST NOT be null. Looked up by index, not GetValueOrNull: that
  // maps "id": null to the same Null as an absent id, so a malformed request
  // was dropped as a notification instead of being answered with -32600. An
  // object id was even echoed back as the response id.
  idIdx := doc.GetValueIndex('id');
  if idIdx >= 0 then
  begin
    if not McpIsValidRequestId(doc.Values[idIdx]) then
      exit;
    aRequestId := doc.Values[idIdx];
  end;

  result := mrpValid;
end;

function TMcpJsonRpcProcessor.ServerInfo: variant;
begin
  result := _ObjFast(['name', fServerName, 'version', fServerVersion]);
end;

function TMcpJsonRpcProcessor.FinalizeResult(const aResult: variant;
  const aResultType: RawUtf8): variant;
var
  doc: TDocVariantData;
  src: PDocVariantData;
  meta: PDocVariantData;
  i: PtrInt;
begin
  // Copy the handler payload, then stamp the protocol fields on top. Copying
  // (instead of mutating aResult) keeps handlers free to return shared or
  // cached documents without us writing into them.
  doc.InitObject([], JSON_FAST);
  src := _Safe(aResult);
  if src^.IsObject then
    for i := 0 to src^.Count - 1 do
      doc.AddValue(src^.Names[i], src^.Values[i])
  else if not VarIsVoid(aResult) then
    // an array or a scalar cannot be a result: every MCP result is an object.
    // Copying nothing (the previous behaviour) turned a broken handler into a
    // silently empty success — fail loudly instead, it becomes -32603.
    raise EMcpException.CreateUtf8(
      'MCP result must be a JSON object, got %', [VariantToUtf8(aResult)]);

  // AddOrUpdateValue, not AddValue: TDocVariantData happily stores a SECOND
  // entry under an existing name, and every later lookup would still see the
  // handler's stale value while the wire carries both.
  doc.AddOrUpdateValue('resultType', RawUtf8ToVariant(aResultType));

  // merge into an existing _meta rather than replacing it: a handler may
  // already have attached its own keys (e.g. a subscriptionId)
  if doc.GetAsDocVariant('_meta', meta) and meta^.IsObject then
    meta^.AddOrUpdateValue(MCP_META_SERVER_INFO, ServerInfo)
  else
    doc.AddOrUpdateValue('_meta', _ObjFast([MCP_META_SERVER_INFO, ServerInfo]));

  result := variant(doc);
end;

function TMcpJsonRpcProcessor.ValidateRequestMeta(const aParams: variant;
  out aError: TMcpError): boolean;
var
  meta: PDocVariantData;
  version: RawUtf8;
  i: PtrInt;
begin
  result := false;
  // Always report what we speak, on EVERY _meta rejection — not just on
  // -32022. A client that does not know this server's version has nowhere
  // else to learn it: server/discover is itself a request and needs valid
  // _meta, so an error without the version list would leave a first-contact
  // client with no way forward but guessing.
  aError.Data := _ObjFast([
    'supported', _ArrFast([MCP_PROTOCOL_VERSION])]);

  // _meta lives inside params; a request without params cannot carry the
  // required protocol fields and is malformed
  if not _Safe(aParams)^.GetAsDocVariant('_meta', meta) or
     not meta^.IsObject then
  begin
    aError.Code := JSONRPC_INVALID_PARAMS;
    aError.Message := 'Missing _meta: ' + MCP_META_PROTOCOL_VERSION +
      ' and ' + MCP_META_CLIENT_CAPABILITIES + ' are required on every request';
    exit;
  end;

  if not meta^.GetAsRawUtf8(MCP_META_PROTOCOL_VERSION, version) or
     (version = '') then
  begin
    aError.Code := JSONRPC_INVALID_PARAMS;
    aError.Message := 'Missing required _meta field ' + MCP_META_PROTOCOL_VERSION;
    exit;
  end;

  // clientCapabilities is REQUIRED even when empty: its presence is what tells
  // the server the client declared *nothing*, as opposed to having forgotten
  // the field. Without that distinction -32021 could never be decided.
  if meta^.GetValueIndex(MCP_META_CLIENT_CAPABILITIES) < 0 then
  begin
    aError.Code := JSONRPC_INVALID_PARAMS;
    aError.Message := 'Missing required _meta field ' + MCP_META_CLIENT_CAPABILITIES;
    exit;
  end;

  for i := 0 to high(MCP_SUPPORTED_PROTOCOL_VERSIONS) do
    if MCP_SUPPORTED_PROTOCOL_VERSIONS[i] = version then
    begin
      result := true;
      exit;
    end;

  // unsupported version: the client needs the list to pick a common one
  aError.Code := MCP_ERROR_UNSUPPORTED_PROTOCOL_VERSION;
  aError.Message := 'Unsupported protocol version';
  aError.Data := _ObjFast([
    'supported', _ArrFast([MCP_PROTOCOL_VERSION]),
    'requested', version]);
end;

procedure TMcpJsonRpcProcessor.RegisterExtension(const aId: RawUtf8;
  const aSettings: variant);
begin
  // EMcpException, not one of the request-error descendants: this is a wiring
  // mistake in the server itself, not something a client did
  if not McpIsValidExtensionId(aId) then
    raise EMcpException.CreateUtf8(
      '%.RegisterExtension: invalid extension id "%" - an identifier needs a ' +
      'prefix ("com.example/name"), see the _meta key naming rules', [self, aId]);
  fExtensionsSafe.Lock;
  try
    if fExtensions.VarType = varEmpty then
      fExtensions.InitFast(dvObject);
    // "an empty object indicates support with no additional settings"
    if VarIsEmptyOrNull(aSettings) then
      fExtensions.AddOrUpdateValue(aId, _ObjFast([]))
    else
      fExtensions.AddOrUpdateValue(aId, aSettings);
  finally
    fExtensionsSafe.UnLock;
  end;
end;

procedure TMcpJsonRpcProcessor.RegisterExtension(const aId: RawUtf8);
begin
  RegisterExtension(aId, Null);
end;

function TMcpJsonRpcProcessor.HandleDiscover: variant;
var
  caps: TDocVariantData;
begin
  // Servers MUST implement server/discover. It reports what a client would
  // otherwise have learned from `initialize`: versions, capabilities, identity.
  // (serverInfo lands in _meta via FinalizeResult, where the spec puts it.)
  // listChanged/subscribe are advertised because the registry raises those
  // notifications itself (see RegisterTool/RegisterResource) — a client that
  // opens subscriptions/listen for them will really be told about changes.
  // A host that cannot deliver them switches them off: AdvertiseListNotifications.
  if fAdvertiseListNotifications then
    caps.InitObject([
      'tools', _ObjFast(['listChanged', true]),
      'prompts', _ObjFast(['listChanged', true]),
      'resources', _ObjFast([
        'listChanged', true,
        'subscribe', true])], JSON_FAST)
  else
    caps.InitObject([
      'tools', _ObjFast([]),
      'prompts', _ObjFast([]),
      'resources', _ObjFast([])], JSON_FAST);
  // "Servers that support completions MUST declare the completions
  // capability" — an empty object, it has no sub-features
  caps.AddValue('completions', _ObjFast([]));
  // extensions is OMITTED when none are registered rather than sent empty: an
  // empty map and an absent field mean the same thing, and the absent one does
  // not invite a client to look for settings that are not there
  // copy under the lock: variant(fExtensions) walks the document, and a
  // concurrent AddOrUpdateValue may be reallocating it mid-walk
  fExtensionsSafe.Lock;
  try
    if fExtensions.Count > 0 then
      caps.AddValue('extensions', variant(fExtensions));
  finally
    fExtensionsSafe.UnLock;
  end;
  result := _ObjFast([
    'supportedVersions', _ArrFast([MCP_PROTOCOL_VERSION]),
    'capabilities', variant(caps)]);
end;

function TMcpJsonRpcProcessor.CreateSuccessResponse(const aRequestId, aResult: variant;
  const aResultType: RawUtf8): RawUtf8;
var
  response: variant;
begin
  response := CreateResponse(aRequestId);
  _ObjAddProp('result', FinalizeResult(aResult, aResultType), response);
  result := ToUtf8(response);
end;

function TMcpJsonRpcProcessor.CreateError(const aRequestId: variant;
  aErrorCode: integer; const aErrorMsg: RawUtf8): RawUtf8;
begin
  result := CreateError(aRequestId, aErrorCode, aErrorMsg, Null);
end;

function TMcpJsonRpcProcessor.CreateError(const aRequestId: variant;
  aErrorCode: integer; const aErrorMsg: RawUtf8; const aData: variant): RawUtf8;
begin
  result := ToUtf8(CreateErrorResponse(aRequestId, aErrorCode, aErrorMsg, aData));
end;


{ ************ TMcpRecordTool / TMcpToolBase<T> Implementation }

constructor TMcpRecordTool.CreateTyped(aParamsInfo: PRttiInfo;
  const aName, aDescription: RawUtf8);
begin
  inherited Create;
  // checked here, at wiring time: anything but a record would only fail on the
  // first call, with a schema that silently published no parameters
  if (aParamsInfo = nil) or
     not (aParamsInfo^.Kind in rkRecordTypes) then
    raise EMcpException.CreateUtf8(
      '%.CreateTyped("%"): the arguments must be described by a record type',
      [self, aName]);
  fParamsInfo := aParamsInfo;
  fName := aName;
  fDescription := aDescription;
end;

function TMcpRecordTool.ParamsRtti: TRttiCustom;
begin
  if fParamsInfo = nil then
    raise EMcpException.CreateUtf8('%("%") was created without CreateTyped: ' +
      'it has no parameter record', [self, fName]);
  result := Rtti.RegisterType(fParamsInfo);
end;

function TMcpRecordTool.GetName: RawUtf8;
begin
  result := fName;
end;

function TMcpRecordTool.GetDescription: RawUtf8;
begin
  result := fDescription;
end;

procedure TMcpRecordTool.MirrorToHeader(const aPropertyPath, aHeaderName: RawUtf8);
var
  n: PtrInt;
begin
  if aPropertyPath = '' then
    raise EMcpException.CreateUtf8(
      '%.MirrorToHeader: empty property path', [self]);
  n := length(fMirrored);
  SetLength(fMirrored, n + 1);
  CsvToRawUtf8DynArray(pointer(aPropertyPath), fMirrored[n].Path, '.');
  fMirrored[n].Name := aHeaderName;
  // build the schema once, now: an annotation that violates a constraint (bad
  // token, wrong type, duplicate name, unreachable path) must fail where the
  // tool is wired up, not on the first client call
  GetInputSchema;
end;

// find a field from its MarkOptional() path, through arrays and nested records
function FindFieldPath(aRtti: TRttiCustom; const aPath: RawUtf8): boolean;
var
  p: PUtf8Char;
  step: RawUtf8;
  prop: PRttiCustomProp;
  depth: integer;
begin
  result := false;
  depth := 0;
  p := pointer(aPath);
  while p <> nil do
  begin
    GetNextItem(p, '.', step);
    prop := aRtti.Props.Find(step);
    if (step = '') or
       (prop = nil) then
      exit;
    aRtti := prop^.Value;
    if p = nil then
      break;
    while SchemaHasItems(aRtti, depth) do
    begin
      aRtti := aRtti.ArrayRtti;
      inc(depth);
    end;
    if not SchemaHasFields(aRtti, depth) then
      exit; // nothing published nor checked below
    inc(depth);
  end;
  result := aPath <> '';
end;

procedure TMcpRecordTool.MarkOptional(const aPropertyNames: array of RawUtf8);
var
  i: PtrInt;
  name: RawUtf8;
begin
  for i := 0 to high(aPropertyNames) do
  begin
    name := LowerCaseU(aPropertyNames[i]);
    // checked against the record NOW: a typo would otherwise silently leave
    // the field required forever, and the tool would refuse valid calls
    if not FindFieldPath(ParamsRtti, name) then
      raise EMcpException.CreateUtf8(
        '%.MarkOptional: "%" is not a property of the parameter record',
        [self, aPropertyNames[i]]);
    if FindPropName(fOptional, name) < 0 then
      AddRawUtf8(fOptional, name);
  end;
end;

// find the argument aName, ignoring the case as the loader of a typed tool does
// - aIndex is -1 if it was not sent
// - returns false if it was sent more than once, whatever the case: the loader
//   takes every one of them, and a header can match only one, so there is no
//   telling which value was meant - the check of the arguments and the one of
//   the headers both refuse it
function FindArgument(aDoc: PDocVariantData; const aName: RawUtf8;
  out aIndex: PtrInt): boolean;
var
  i: PtrInt;
begin
  result := true;
  aIndex := -1;
  if (aDoc = nil) or
     not aDoc^.IsObject then
    exit;
  for i := 0 to aDoc^.Count - 1 do
    if IdemPropNameU(aName, aDoc^.Names[i]) then
      if aIndex < 0 then
        aIndex := i
      else
      begin
        result := false;
        exit;
      end;
end;

type
  // walk the arguments along the record they are loaded into, as deep as the
  // schema describes it
  // - aPath names a value in the messages ('lines[1].qty'), aName is the same
  //   with no index, as in MarkOptional ('lines.qty')
  TMcpArgumentCheck = object
    Optional: TRawUtf8DynArray;
    Missing, Invalid: RawUtf8;
    procedure AddInvalid(const aPath, aReason: RawUtf8);
    procedure CheckRecord(aRtti: TRttiCustom; aDoc: PDocVariantData;
      const aPath, aName: RawUtf8; aDepth: integer);
    procedure CheckValue(aRtti: TRttiCustom; const aValue: variant;
      const aPath, aName: RawUtf8; aDepth: integer);
  end;

procedure TMcpArgumentCheck.AddInvalid(const aPath, aReason: RawUtf8);
begin
  if Invalid <> '' then
    Invalid := Invalid + ', ';
  Invalid := FormatUtf8('%% (%)', [Invalid, aPath, aReason]);
end;

procedure TMcpArgumentCheck.CheckValue(aRtti: TRttiCustom;
  const aValue: variant; const aPath, aName: RawUtf8; aDepth: integer);
var
  doc: PDocVariantData;
  expected: RawUtf8;
  isOptional: boolean;
  i: PtrInt;
begin
  // an item of an array is never optional: only the array itself may be
  isOptional := (aPath <> '') and
                (aPath[length(aPath)] <> ']') and
                (FindPropName(Optional, aName) >= 0);
  if SchemaHasItems(aRtti, aDepth) then
  begin
    if _Safe(aValue, doc) and
       doc^.IsArray then
      for i := 0 to doc^.Count - 1 do
        CheckValue(aRtti.ArrayRtti, doc^.Values[i],
          FormatUtf8('%[%]', [aPath, i]), aName, aDepth + 1)
    else if not (isOptional and
                 VarIsEmptyOrNull(aValue)) then
      expected := 'an array';
  end
  else if SchemaHasFields(aRtti, aDepth) then
  begin
    if _Safe(aValue, doc) and
       not doc^.IsArray then
      CheckRecord(aRtti, doc, aPath + '.', aName + '.', aDepth + 1)
    else if not (isOptional and
                 VarIsEmptyOrNull(aValue)) then
      expected := 'an object';
  end
  else
    expected := TMcpSchemaGenerator.ArgumentTypeError(aRtti, aValue, isOptional);
  if expected <> '' then
    AddInvalid(aPath, 'expected ' + expected);
end;

procedure TMcpArgumentCheck.CheckRecord(aRtti: TRttiCustom;
  aDoc: PDocVariantData; const aPath, aName: RawUtf8; aDepth: integer);
var
  i, idx: PtrInt;
  name: RawUtf8;
begin
  for i := 0 to aRtti.Props.Count - 1 do
  begin
    if aRtti.Props.List[i].Name = '' then
      continue;
    name := LowerCaseU(aRtti.Props.List[i].Name);
    // {"limit":1,"Limit":9e9}: one value would be checked and the other loaded
    if not FindArgument(aDoc, aRtti.Props.List[i].Name, idx) then
    begin
      AddInvalid(aPath + name, 'sent more than once');
      continue;
    end;
    if idx >= 0 then
    begin
      CheckValue(aRtti.Props.List[i].Value, aDoc^.Values[idx],
        aPath + name, aName + name, aDepth);
      continue;
    end;
    // absent, not empty: `"query": ""` is a value the caller chose and the
    // tool may well accept it. Only a key that never arrived is missing.
    if FindPropName(Optional, aName + name) >= 0 then
      continue;
    if Missing <> '' then
      Missing := Missing + ', ';
    Missing := Missing + aPath + name;
  end;
end;

procedure TMcpRecordTool.CheckArguments(aArgs: PDocVariantData;
  out aMissing, aInvalid: RawUtf8);
var
  check: TMcpArgumentCheck;
begin
  if (aArgs <> nil) and
     not aArgs^.IsObject then
    aArgs := nil; // everything is missing; RecordLoadJson refuses it below
  check.Optional := fOptional;
  check.CheckRecord(ParamsRtti, aArgs, '', '', 0);
  aMissing := check.Missing;
  aInvalid := check.Invalid;
end;

function TMcpRecordTool.GetInputSchema: variant;
var
  schema, node: PDocVariantData;
  i, k, idx: PtrInt;
begin
  result := TMcpSchemaGenerator.GenerateSchema(ParamsRtti.Info, fOptional,
    {aToolInput=}true);
  if fMirrored = nil then
    exit;
  schema := _Safe(result);
  for i := 0 to high(fMirrored) do
  begin
    node := schema;
    for k := 0 to high(fMirrored[i].Path) do
    begin
      if not node^.GetAsDocVariant('properties', node) then
        raise EMcpException.CreateUtf8(
          '%.MirrorToHeader: "%" is not a property of the parameter record',
          [self, RawUtf8ArrayToCsv(fMirrored[i].Path, '.')]);
      idx := node^.GetValueIndex(fMirrored[i].Path[k]);
      if idx < 0 then
        raise EMcpException.CreateUtf8(
          '%.MirrorToHeader: "%" is not a property of the parameter record',
          [self, RawUtf8ArrayToCsv(fMirrored[i].Path, '.')]);
      node := _Safe(node^.Values[idx]);
    end;
    node^.AddOrUpdateValue(MCP_SCHEMA_HEADER_ANNOTATION,
      RawUtf8ToVariant(fMirrored[i].Name));
  end;
  // re-read what we just produced through the same collector the transport
  // uses, so author-time and request-time agree on what is valid
  McpCollectHeaderParams(result);
end;

function TMcpRecordTool.Execute(const aArgs: variant;
  const aAuthCtx: TMcpAuthContext): variant;
var
  params: TSynTempBuffer; // the argument record: on the stack up to 4 KB
  doc: PDocVariantData;
  json, missing, invalid: RawUtf8;
begin
  // Deserialize arguments into typed record
  if _Safe(aArgs, doc) then
    json := doc^.ToJson
  else
  begin
    doc := nil;
    json := '{}';
  end;
  // What the schema publishes as required is now enforced. It used to be
  // decorative: a missing parameter parsed into its zero value and the tool
  // ran on a number the caller never sent. Declaring a field optional
  // (MarkOptional) is how a tool opts out - and then it does not appear in
  // `required` either, so the published contract and this check agree.
  CheckArguments(doc, missing, invalid);
  if missing <> '' then
  begin
    result := _ObjFast([
      'content', _Arr([_ObjFast([
        'type', 'text',
        'text', 'Missing required argument(s): ' + missing])]),
      'isError', true]);
    exit;
  end;
  // ... and so is the TYPE it publishes for each field (the plain standard types
  // only - see TMcpSchemaGenerator.ArgumentTypeError). RecordLoadJson below is
  // lenient by design - it takes the leading integer of 1e30, truncates 0.5,
  // parses "5" and wraps 4294967297 into a 32-bit field - so a caller asking for
  // one thing silently got another. Checked on the parsed values, before that
  // conversion can hide the mismatch; refused as a tool error like the line
  // above, naming every offending field and what it should have been.
  if invalid <> '' then
  begin
    result := _ObjFast([
      'content', _Arr([_ObjFast([
        'type', 'text',
        'text', 'Invalid arguments: they do not match the input schema ' +
                'this tool declares - ' + invalid])]),
      'isError', true]);
    exit;
  end;
  // The parser leaves the record untouched when it fails (jpoClearValues is
  // in neither default option set), and the compiler initializes managed
  // fields only - so a rejected payload used to hand ExecuteTyped
  // uninitialized stack for every plain field. Zero first, then refuse what
  // did not parse.
  // Refused as a TOOL error (isError), not as a JSON-RPC error: the spec
  // splits tools/call failures in two, and puts 'Input validation errors'
  // squarely on the isError side, because that is the half a model can
  // 'use to self-correct and retry with adjusted parameters'
  // (docs/specs/mcp-2026-07-28/server/tools.mdx:760-783). A -32602 would be
  // the protocol half - reserved there for an unknown tool or a request that
  // does not satisfy the CallToolRequest schema, where `arguments` is only
  // typed as an object (schema.mdx CallToolRequestParams; a non-object is
  // refused with -32602 in ExecuteToolCall), so a mismatch against the TOOL's
  // own inputSchema is not an envelope violation. Same shape as the rag tool's
  // empty-query refusal.
  // The buffer is zeroed (InitZero) and finalized below whatever happens: the
  // parser may have filled managed fields (strings, dynamic arrays) before it
  // failed, and ExecuteRecord may raise.
  params.InitZero(ParamsRtti.Size);
  try
    if not RecordLoadJson(params.buf^, json, fParamsInfo) then
    begin
      result := _ObjFast([
        'content', _Arr([_ObjFast([
          'type', 'text',
          'text', 'Invalid arguments: they do not match the input schema ' +
                  'this tool declares. Check the types and send them again.'])]),
        'isError', true]);
      exit;
    end;
    // Execute typed implementation
    result := ExecuteRecord(params.buf^, aAuthCtx);
  finally
    FastRecordClear(params.buf, fParamsInfo);
    params.Done;
  end;
end;

{$ifdef HASGENERICS}

constructor TMcpToolBase<T>.Create(const aName, aDescription: RawUtf8);
begin
  CreateTyped(System.TypeInfo(T), aName, aDescription);
end;

function TMcpToolBase<T>.ExecuteRecord(const aParams;
  const aAuthCtx: TMcpAuthContext): variant;
begin
  result := ExecuteTyped(T(aParams), aAuthCtx);
end;

{$endif HASGENERICS}


{ ************ TMcpResourceBase Implementation }

constructor TMcpResourceBase.Create(const aUri, aName, aDescription, aMimeType: RawUtf8);
begin
  inherited Create;
  fUri := aUri;
  fName := aName;
  fDescription := aDescription;
  fMimeType := aMimeType;
end;

function TMcpResourceBase.GetUri: RawUtf8;
begin
  result := fUri;
end;

function TMcpResourceBase.GetName: RawUtf8;
begin
  result := fName;
end;

function TMcpResourceBase.GetDescription: RawUtf8;
begin
  result := fDescription;
end;

function TMcpResourceBase.GetMimeType: RawUtf8;
begin
  result := fMimeType;
end;

function TMcpResourceBase.Read: RawUtf8;
begin
  result := GetContent;
end;


{ ************ TMcpServer Implementation }

constructor TMcpServer.Create(const aServerName, aServerVersion: RawUtf8);
begin
  inherited Create;
  fSafe.Init;
  fProcessor := TMcpJsonRpcProcessor.Create(aServerName, aServerVersion);
  fTools := TSynDictionary.Create(
    TypeInfo(TRawUtf8DynArray), TypeInfo(TMcpToolDynArray));
  fResources := TSynDictionary.Create(
    TypeInfo(TRawUtf8DynArray), TypeInfo(TMcpResourceDynArray));
  fPrompts := TSynDictionary.Create(
    TypeInfo(TRawUtf8DynArray), TypeInfo(TMcpPromptDynArray));
  fTemplates := TSynDictionary.Create(
    TypeInfo(TRawUtf8DynArray), TypeInfo(TMcpResourceTemplateDynArray));
  fActive := false;
  fListCacheTtlMs := MCP_CACHE_TTL_DEFAULT;
  fReadCacheTtlMs := MCP_CACHE_TTL_DEFAULT;
  // never assume a shared cache is safe: both default to private
  fListCacheScope := mcsPrivate;
  fReadCacheScope := mcsPrivate;
  fSubscriptionSafe.Init;
  fMaxSubscriptions := 8; // see the property: each one holds a worker thread
  // half the global cap: a legitimate client keeps several thematic streams
  // open (tools, prompts, resources, unfiltered), so a tight bound would break
  // normal use - but nobody gets to hold more than half the pool either
  fMaxPerPrincipal := 4;
  fMaxSubscriptionSeconds := 3600;
  fListPageSize := MCP_DEFAULT_PAGE_SIZE;
  // generous enough that no honest schema hits them, small enough that a
  // pathological one cannot exhaust a client's validator
  fSchemaMaxDepth := 32;
  fSchemaMaxNodes := 4096;
end;

function TMcpServer.OpenSubscription(const aRequestId,
  aParams: variant; const aPrincipal: RawUtf8): TMcpSubscription;
var
  i, n, mine: PtrInt;
begin
  result := nil;
  fSubscriptionSafe.Lock;
  try
    n := length(fSubscriptions);
    if n >= fMaxSubscriptions then
      exit; // caller turns this into an error response
    if fMaxPerPrincipal > 0 then
    begin
      // Counted under the same lock that appends below, or two requests from
      // one caller could both pass the check and then both append.
      mine := 0;
      for i := 0 to n - 1 do
        if fSubscriptions[i].Principal = aPrincipal then
          inc(mine);
      if mine >= fMaxPerPrincipal then
        exit;
    end;
    result := TMcpSubscription.Create(aRequestId,
      McpParseNotificationFilter(aParams), aPrincipal);
    SetLength(fSubscriptions, n + 1);
    fSubscriptions[n] := result;
  finally
    fSubscriptionSafe.UnLock;
  end;
end;

procedure TMcpServer.CloseSubscription(aSubscription: TMcpSubscription);
var
  i, n: PtrInt;
begin
  if aSubscription = nil then
    exit;
  fSubscriptionSafe.Lock;
  try
    n := length(fSubscriptions);
    for i := 0 to n - 1 do
      if fSubscriptions[i] = aSubscription then
      begin
        // remove BEFORE freeing, and while holding the lock: a concurrent
        // Broadcast must never reach an object that is about to be released
        if i < n - 1 then
          MoveFast(fSubscriptions[i + 1], fSubscriptions[i],
            (n - 1 - i) * SizeOf(pointer));
        SetLength(fSubscriptions, n - 1);
        break;
      end;
  finally
    fSubscriptionSafe.UnLock;
  end;
  aSubscription.Cancel;
  aSubscription.Free;
end;

function TMcpServer.SubscriptionCount: integer;
begin
  fSubscriptionSafe.Lock;
  try
    result := length(fSubscriptions);
  finally
    fSubscriptionSafe.UnLock;
  end;
end;

procedure TMcpServer.CancelAllSubscriptions;
var
  i: PtrInt;
begin
  fSubscriptionSafe.Lock;
  try
    for i := 0 to high(fSubscriptions) do
      fSubscriptions[i].Cancel('the server is shutting down');
  finally
    fSubscriptionSafe.UnLock;
  end;
end;

procedure TMcpServer.Broadcast(const aNotification, aUri: RawUtf8);
var
  i: PtrInt;
  sub: TMcpSubscription;
  wants: boolean;
  json: RawUtf8;
begin
  fSubscriptionSafe.Lock;
  try
    // Push() under the registry lock on purpose: it is a short append into the
    // subscription's own queue, and holding the lock is what guarantees the
    // object is still alive (CloseSubscription unlinks under the same lock).
    for i := 0 to high(fSubscriptions) do
    begin
      sub := fSubscriptions[i];
      wants := false; // every branch below sets it or raises - for the compiler
      if aNotification = 'notifications/tools/list_changed' then
        wants := sub.Filter.ToolsListChanged
      else if aNotification = 'notifications/prompts/list_changed' then
        wants := sub.Filter.PromptsListChanged
      else if aNotification = 'notifications/resources/list_changed' then
        wants := sub.Filter.ResourcesListChanged
      else if aNotification = 'notifications/resources/updated' then
        wants := sub.WatchesResource(aUri)
      else
        // an unrouted notification is a WIRING bug, not a filter decision: the
        // capability was announced, the notify method exists, and the message
        // would vanish here without a trace. Fail loudly instead.
        raise EMcpException.CreateUtf8(
          'Broadcast: no subscription filter routes %', [aNotification]);
      if not wants then
        continue;
      // every message on the stream carries the subscription id, which is the
      // id of the listen request — that is how a client demultiplexes stdio
      json := _Safe(_ObjFast([
        'jsonrpc', '2.0',
        'method', aNotification,
        'params', _ObjFast([
          '_meta', _ObjFast([MCP_META_SUBSCRIPTION_ID, sub.Id])])]))^.ToJson;
      if aUri <> '' then
        json := _Safe(_ObjFast([
          'jsonrpc', '2.0',
          'method', aNotification,
          'params', _ObjFast([
            '_meta', _ObjFast([MCP_META_SUBSCRIPTION_ID, sub.Id]),
            'uri', aUri])]))^.ToJson;
      sub.Push(json);
    end;
  finally
    fSubscriptionSafe.UnLock;
  end;
end;

procedure TMcpServer.NotifyToolsListChanged;
begin
  Broadcast('notifications/tools/list_changed', '');
end;

procedure TMcpServer.NotifyResourcesListChanged;
begin
  Broadcast('notifications/resources/list_changed', '');
end;

procedure TMcpServer.NotifyPromptsListChanged;
begin
  Broadcast('notifications/prompts/list_changed', '');
end;

procedure TMcpServer.NotifyResourceUpdated(const aUri: RawUtf8);
begin
  if aUri <> '' then
    Broadcast('notifications/resources/updated', aUri);
end;

function TMcpServer.SubscriptionAcknowledgement(
  aSubscription: TMcpSubscription): RawUtf8;
var
  agreed: TDocVariantData;
  uris: TDocVariantData;
  i: PtrInt;
begin
  // "The notifications field in the acknowledgment reflects the subset the
  // server agreed to honor. Notification types the server does not support are
  // omitted." All three fire here, so all three are echoed back when asked for.
  agreed.InitObject([], JSON_FAST);
  if aSubscription.Filter.ToolsListChanged then
    agreed.AddValue('toolsListChanged', true);
  if aSubscription.Filter.PromptsListChanged then
    agreed.AddValue('promptsListChanged', true);
  if aSubscription.Filter.ResourcesListChanged then
    agreed.AddValue('resourcesListChanged', true);
  if aSubscription.Filter.ResourceSubscriptions <> nil then
  begin
    uris.InitArray([], JSON_FAST);
    for i := 0 to high(aSubscription.Filter.ResourceSubscriptions) do
      uris.AddItem(aSubscription.Filter.ResourceSubscriptions[i]);
    agreed.AddValue('resourceSubscriptions', variant(uris));
  end;
  result := _Safe(_ObjFast([
    'jsonrpc', '2.0',
    'method', 'notifications/subscriptions/acknowledged',
    'params', _ObjFast([
      '_meta', _ObjFast([MCP_META_SUBSCRIPTION_ID, aSubscription.Id]),
      'notifications', variant(agreed)])]))^.ToJson;
end;

function TMcpServer.SubscriptionCancelledNotification(
  aSubscription: TMcpSubscription): RawUtf8;
var
  params: TDocVariantData;
  reason: RawUtf8;
begin
  // "A server MUST send notifications/cancelled referencing a
  // subscriptions/listen request ID when it tears down that subscription
  // stream." That is the only purpose a server may send it for — it is NOT a
  // general-purpose "I gave up on your request" message.
  // The empty subscriptions/listen response (SubscriptionEndResponse) is a
  // separate SHOULD and follows this one: this says why the stream ends, that
  // one closes the long-lived request it belongs to.
  params.InitObject([
    'requestId', aSubscription.Id,
    '_meta', _ObjFast([MCP_META_SUBSCRIPTION_ID, aSubscription.Id])], JSON_FAST);
  reason := aSubscription.CancelReason;
  if reason <> '' then
    params.AddValue('reason', RawUtf8ToVariant(reason));
  result := _Safe(_ObjFast([
    'jsonrpc', '2.0',
    'method', 'notifications/cancelled',
    'params', variant(params)]))^.ToJson;
end;

function TMcpServer.SubscriptionEndResponse(
  aSubscription: TMcpSubscription): RawUtf8;
var
  res: variant;
begin
  // the JSON-RPC response to the long-lived request: a completion result that
  // says "this ended on purpose", as opposed to a stream that just stops
  // (CreateSuccessResponse stamps the mandatory resultType and the
  // recommended serverInfo)
  res := _ObjFast(['_meta',
    _ObjFast([MCP_META_SUBSCRIPTION_ID, aSubscription.Id])]);
  result := fProcessor.CreateSuccessResponse(aSubscription.Id, res);
end;

procedure TMcpServer.AddCacheHints(var aResult: variant; aMethod: TMcpMethod;
  aPersonalized: boolean);
var
  doc: PDocVariantData;
  ttl: integer;
  scope: TMcpCacheScope;
begin
  // "Servers MUST include caching hints on results with resultType 'complete'
  // returned by server/discover, tools/list, prompts/list, resources/list,
  // resources/templates/list and resources/read." Deciding that here — in one
  // place keyed on the method — keeps a new handler from silently omitting
  // them, and keeps the list next to the spec sentence it implements.
  // Read each setting exactly once into a local: a server reconfigured while
  // requests are in flight then yields the old or the new value, never a mix.
  case aMethod of
    mcpDiscover,
    mcpToolsList,
    mcpResourcesList,
    mcpResourcesTemplatesList,
    mcpPromptsList:
      begin
        ttl := fListCacheTtlMs;
        scope := fListCacheScope;
      end;
    mcpResourcesRead:
      begin
        ttl := fReadCacheTtlMs;
        scope := fReadCacheScope;
      end;
  else
    exit; // tools/call is not cacheable: it has side effects
  end;
  if ttl < 0 then
    ttl := 0; // spec: servers MUST provide a ttlMs >= 0
  if aPersonalized then
  begin
    // A resources/read whose answer was shaped by this caller's input responses
    // is by definition not the same answer for the next caller. Handing a proxy
    // `public` on it is exactly the cross-authorization-context replay the spec
    // warns about, so a retry never carries a shareable or reusable hint.
    ttl := 0;
    scope := mcsPrivate;
  end;
  doc := _Safe(aResult);
  if not doc^.IsObject then
    exit; // FinalizeResult rejects that anyway, with a better message
  doc^.AddOrUpdateValue('ttlMs', ttl);
  doc^.AddOrUpdateValue('cacheScope', RawUtf8ToVariant(MCP_CACHE_SCOPE[scope]));
end;

destructor TMcpServer.Destroy;
var
  i: PtrInt;
begin
  Stop;
  // Release any stream still registered. Reaching this with a non-empty list
  // means a transport was not stopped first — its worker would then drain a
  // queue belonging to a freed server, so callers MUST free the transport
  // before the server (as the demos and tests do). Cancel first, so a thread
  // that is between two turns leaves its loop instead of touching the object.
  fSubscriptionSafe.Lock;
  try
    for i := 0 to high(fSubscriptions) do
    begin
      fSubscriptions[i].Cancel;
      fSubscriptions[i].Free;
    end;
    fSubscriptions := nil;
  finally
    fSubscriptionSafe.UnLock;
  end;
  fTools.Free;
  fResources.Free;
  fPrompts.Free;
  fTemplates.Free;
  fProcessor.Free;
  fSubscriptionSafe.Done;
  fSafe.Done;
  inherited;
end;

procedure TMcpServer.RegisterTool(aTool: IMcpTool);
var
  name, reason: RawUtf8;
begin
  if aTool = nil then
    exit;
  name := aTool.GetName;
  // Check the schema HERE, once, instead of on every tools/list: a tool whose
  // schema carries a network $ref or an unbounded nesting would be handed to
  // every client, and each of them would have to refuse it. Failing at
  // registration puts the error where the tool is defined.
  if not McpCheckSchema(aTool.GetInputSchema, fSchemaMaxDepth, fSchemaMaxNodes,
       reason) then
    raise EMcpException.CreateUtf8(
      '%.RegisterTool("%"): unusable inputSchema - %', [self, name, reason]);
  fSafe.Lock;
  try
    if fTools.Add(name, aTool) < 0 then
      raise EMcpException.CreateUtf8(
        '%.RegisterTool: a tool named "%" is already registered', [self, name]);
  finally
    fSafe.UnLock;
  end;
  // outside the registry lock: the fan-out takes a different lock, and telling
  // subscribers is what makes the advertised listChanged capability true
  NotifyToolsListChanged;
end;

procedure TMcpServer.RegisterResource(aResource: IMcpResource);
var
  uri: RawUtf8;
begin
  if aResource = nil then
    exit;
  uri := aResource.GetUri;
  fSafe.Lock;
  try
    if fResources.Add(uri, aResource) < 0 then
      raise EMcpException.CreateUtf8(
        '%.RegisterResource: "%" is already registered', [self, uri]);
  finally
    fSafe.UnLock;
  end;
  NotifyResourcesListChanged;
end;

function TMcpServer.UnregisterTool(const aName: RawUtf8): boolean;
begin
  fSafe.Lock;
  try
    result := fTools.Delete(aName) >= 0;
  finally
    fSafe.UnLock;
  end;
  if result then
    NotifyToolsListChanged;
end;

function TMcpServer.UnregisterResource(const aUri: RawUtf8): boolean;
begin
  fSafe.Lock;
  try
    result := fResources.Delete(aUri) >= 0;
  finally
    fSafe.UnLock;
  end;
  if result then
    NotifyResourcesListChanged;
end;

procedure TMcpServer.RegisterPrompt(aPrompt: IMcpPrompt);
var
  name: RawUtf8;
begin
  if aPrompt = nil then
    exit;
  name := aPrompt.GetName;
  fSafe.Lock;
  try
    if fPrompts.Add(name, aPrompt) < 0 then
      raise EMcpException.CreateUtf8(
        '%.RegisterPrompt: a prompt named "%" is already registered', [self, name]);
  finally
    fSafe.UnLock;
  end;
  NotifyPromptsListChanged;
end;

function TMcpServer.UnregisterPrompt(const aName: RawUtf8): boolean;
begin
  fSafe.Lock;
  try
    result := fPrompts.Delete(aName) >= 0;
  finally
    fSafe.UnLock;
  end;
  if result then
    NotifyPromptsListChanged;
end;

procedure TMcpServer.Start;
begin
  // Validate the authorization configuration HERE, where it is still a startup
  // error a developer sees — not on the first request, where it would be a
  // runtime failure in front of a user, or worse, silently serve a metadata
  // document no client can act on.
  if fTokenVerifier <> nil then
  begin
    if fAuthResource = '' then
      raise EMcpException.CreateU('A protected server needs AuthResource: ' +
        'without a canonical URI there is no audience to validate against');
    if fAuthorizationServers = nil then
      // "The Protected Resource Metadata document returned by the MCP server
      // MUST include the authorization_servers field containing at least one
      // authorization server." A document without it tells a client nothing
      // about where to obtain a token, so it could never come back with one.
      raise EMcpException.CreateU('A protected server MUST name at least one ' +
        'entry in AuthorizationServers: a client has no other way to learn ' +
        'where to authenticate');
  end;
  fSafe.Lock;
  try
    fActive := true;
  finally
    fSafe.UnLock;
  end;
end;

procedure TMcpServer.Stop;
begin
  fSafe.Lock;
  try
    fActive := false;
  finally
    fSafe.UnLock;
  end;
end;

function TMcpServer.IsActive: boolean;
begin
  result := fActive;
end;

function TMcpServer.SortedKeys(aRegistry: TSynDictionary): TRawUtf8DynArray;
var
  keys: PRawUtf8Array;
  i: PtrInt;
begin
  result := nil;
  fSafe.Lock;
  try
    SetLength(result, aRegistry.Count);
    keys := aRegistry.Keys.Value^;
    for i := 0 to high(result) do
      result[i] := keys[i];
  finally
    fSafe.UnLock;
  end;
  // sorted, so every listing is a well-defined sequence (see the note below)
  QuickSortRawUtf8(result, length(result));
end;

function TMcpServer.SortedToolNames: TRawUtf8DynArray;
begin
  result := SortedKeys(fTools);
end;

function TMcpServer.SortedResourceUris: TRawUtf8DynArray;
begin
  result := SortedKeys(fResources);
end;

// Every registry listing goes through SortedKeys: a dictionary enumerates in
// hash order, which is neither stable across insertions nor the same on two
// machines. Pagination over that would repeat some entries and skip others;
// even unpaginated it would make the lists a moving target for caches and diffs.

function TMcpServer.SortedPromptNames: TRawUtf8DynArray;
begin
  result := SortedKeys(fPrompts);
end;

function TMcpServer.ListPrompts(const aParams: variant): variant;
var
  doc, promptsList: TDocVariantData;
  names: TRawUtf8DynArray;
  prompt: IMcpPrompt;
  cursor, nextCursor, txt: RawUtf8;
  promptObj, args: variant;
  first, last, i: PtrInt;
  hasCursor: boolean;
begin
  names := SortedPromptNames;
  hasCursor := McpRequestCursor(aParams, cursor);
  McpPageRange(names, cursor, hasCursor, fListPageSize, first, last, nextCursor);

  doc.InitObject([], JSON_FAST);
  promptsList.InitArray([], JSON_FAST);
  for i := first to last do
  begin
    fSafe.Lock;
    try
      if not fPrompts.FindAndCopy(names[i], prompt) then
        prompt := nil;
    finally
      fSafe.UnLock;
    end;
    if prompt = nil then
      continue;
    // A FRESH variant per entry. Reusing one TDocVariantData and calling
    // InitObject again would leak: Init() nils VName/VValue without releasing
    // them (it is written for an uninitialized record), so every entry after
    // the first orphans its predecessor's arrays.
    promptObj := _ObjFast(['name', names[i]]);
    // title/description/arguments are all OPTIONAL: emit them only when the
    // prompt actually supplies one, rather than shipping empty strings a client
    // would then have to treat as "present but blank"
    txt := prompt.GetTitle;
    if txt <> '' then
      _ObjAddProp('title', txt, promptObj);
    txt := prompt.GetDescription;
    if txt <> '' then
      _ObjAddProp('description', txt, promptObj);
    args := prompt.GetArguments;
    if _Safe(args)^.IsArray and
       (_Safe(args)^.Count > 0) then
      _ObjAddProp('arguments', args, promptObj);
    promptsList.AddItem(promptObj);
  end;

  doc.AddValue('prompts', variant(promptsList));
  if nextCursor <> '' then
    doc.AddValue(MCP_RESULT_NEXT_CURSOR, RawUtf8ToVariant(nextCursor));
  result := variant(doc);
end;

function TMcpServer.GetPrompt(const aParams: variant;
  const aContext: TMcpCallContext): variant;
var
  doc, res: PDocVariantData;
  promptName: RawUtf8;
  args, rendered: variant;
  prompt: IMcpPrompt;
  interactive: IMcpInteractivePrompt;
  wrap: TDocVariantData;
begin
  // Single-argument _Safe: it always yields a usable (possibly empty) doc, so a
  // non-object `params` produces a clean -32602 below instead of dereferencing
  // an unset pointer. The two-argument overload leaves its out-param untouched
  // when it returns false — safe only as long as the caller checks, and this
  // code must not depend on a guard that lives in another function.
  doc := _Safe(aParams);
  if not doc^.GetAsRawUtf8('name', promptName) then
    raise EMcpInvalidParams.CreateU('Missing prompt name in prompts/get');
  args := doc^.GetValueOrDefault('arguments', Null);

  fSafe.Lock;
  try
    if not fPrompts.FindAndCopy(promptName, prompt) then
      // "Invalid prompt name: -32602" — naming something that does not exist is
      // bad input, not a server failure
      raise EMcpInvalidParams.CreateUtf8('Prompt not found: %', [promptName]);
  finally
    fSafe.UnLock;
  end;

  // A prompt that opted into Multi Round-Trip Requests gets the full context;
  // every other prompt keeps the two-argument call it was written against.
  if Supports(prompt, IMcpInteractivePrompt, interactive) then
    rendered := interactive.RenderInteractive(args, aContext)
  else
    rendered := prompt.Render(args, aContext.Auth);

  // Convenience: a prompt may return just the messages array. Wrapping it here
  // means every prompt does not have to build the envelope, and the result
  // still leaves this method as the object the spec requires.
  res := _Safe(rendered);
  if res^.IsArray then
  begin
    wrap.InitObject(['messages', rendered], JSON_FAST);
    result := variant(wrap);
  end
  else if res^.IsObject then
    result := rendered
  else
    // neither shape: the prompt is broken, and shipping it would produce a
    // result no client can read
    raise EMcpException.CreateUtf8(
      'prompt % returned neither a messages array nor a result object',
      [promptName]);
end;

procedure TMcpServer.RegisterResourceTemplate(aTemplate: IMcpResourceTemplate);
var
  uri: RawUtf8;
begin
  if aTemplate = nil then
    exit;
  uri := aTemplate.GetUriTemplate;
  fSafe.Lock;
  try
    if fTemplates.Add(uri, aTemplate) < 0 then
      raise EMcpException.CreateUtf8(
        '%.RegisterResourceTemplate: "%" is already registered', [self, uri]);
  finally
    fSafe.UnLock;
  end;
  // A template widens the resource surface, so the resources list changed as
  // far as a client is concerned — there is no separate templates notification.
  NotifyResourcesListChanged;
end;

function TMcpServer.UnregisterResourceTemplate(const aUriTemplate: RawUtf8): boolean;
begin
  fSafe.Lock;
  try
    result := fTemplates.Delete(aUriTemplate) >= 0;
  finally
    fSafe.UnLock;
  end;
  if result then
    NotifyResourcesListChanged;
end;

function TMcpServer.ToolHeaderParams(
  const aToolName: RawUtf8): TMcpHeaderParamDynArray;
var
  tool: IMcpTool;
begin
  result := nil;
  fSafe.Lock;
  try
    if not fTools.FindAndCopy(aToolName, tool) then
      tool := nil;
  finally
    fSafe.UnLock;
  end;
  if tool = nil then
    exit;
  result := McpCollectHeaderParams(tool.GetInputSchema);
end;

procedure TMcpServer.RegisterExtension(const aId: RawUtf8;
  const aSettings: variant);
begin
  // no lock and no list_changed broadcast: extensions are declared at wiring
  // time and only ever read by server/discover, which is not a cached list
  fProcessor.RegisterExtension(aId, aSettings);
end;

procedure TMcpServer.RegisterExtension(const aId: RawUtf8);
begin
  fProcessor.RegisterExtension(aId);
end;

function TMcpServer.SortedTemplateUris: TRawUtf8DynArray;
begin
  result := SortedKeys(fTemplates);
end;

function TMcpServer.ListResourceTemplates(const aParams: variant): variant;
var
  doc, list: TDocVariantData;
  obj: variant;
  uris: TRawUtf8DynArray;
  tpl: IMcpResourceTemplate;
  cursor, nextCursor, txt: RawUtf8;
  first, last, i: PtrInt;
  hasCursor: boolean;
begin
  uris := SortedTemplateUris;
  hasCursor := McpRequestCursor(aParams, cursor);
  McpPageRange(uris, cursor, hasCursor, fListPageSize, first, last, nextCursor);

  doc.InitObject([], JSON_FAST);
  list.InitArray([], JSON_FAST);
  for i := first to last do
  begin
    fSafe.Lock;
    try
      if not fTemplates.FindAndCopy(uris[i], tpl) then
        tpl := nil;
    finally
      fSafe.UnLock;
    end;
    if tpl = nil then
      continue;
    // fresh variant per entry — see ListPrompts for why reuse leaks
    obj := _ObjFast([
      'uriTemplate', uris[i],
      'name', tpl.GetName]);
    txt := tpl.GetTitle;
    if txt <> '' then
      _ObjAddProp('title', txt, obj);
    txt := tpl.GetDescription;
    if txt <> '' then
      _ObjAddProp('description', txt, obj);
    txt := tpl.GetMimeType;
    if txt <> '' then
      _ObjAddProp('mimeType', txt, obj);
    list.AddItem(obj);
  end;

  doc.AddValue('resourceTemplates', variant(list));
  if nextCursor <> '' then
    doc.AddValue(MCP_RESULT_NEXT_CURSOR, RawUtf8ToVariant(nextCursor));
  result := variant(doc);
end;

function TMcpServer.CompleteArgument(const aParams: variant;
  const aAuthCtx: TMcpAuthContext): variant;
var
  doc, refDoc, argDoc, ctxDoc: PDocVariantData;
  refType, refName, argName, argValue: RawUtf8;
  target: IMcpCompletable;
  prompt: IMcpPrompt;
  tpl: IMcpResourceTemplate;
  values: TRawUtf8DynArray;
  arr: TDocVariantData;
  completion: TDocVariantData;
  ctx: variant;
  total, i: PtrInt;
  truncated: boolean;
begin
  doc := _Safe(aParams);
  if not doc^.GetAsDocVariant('ref', refDoc) or
     not refDoc^.GetAsRawUtf8('type', refType) then
    raise EMcpInvalidParams.CreateU('completion/complete needs a ref with a type');
  if not doc^.GetAsDocVariant('argument', argDoc) or
     not argDoc^.IsObject then
    raise EMcpInvalidParams.CreateU('completion/complete needs an argument object');
  argName := argDoc^.U['name'];
  argValue := argDoc^.U['value'];
  if argName = '' then
    raise EMcpInvalidParams.CreateU('completion/complete needs argument.name');
  // Already-resolved arguments, so a suggestion can depend on an earlier choice.
  // A `context` of the wrong shape is refused rather than silently read as "no
  // context": the caller would otherwise get suggestions computed without the
  // constraint it believed it had sent.
  SetVariantNull(ctx);
  if doc^.GetValueIndex('context') >= 0 then
    if doc^.GetAsDocVariant('context', ctxDoc) and
       ctxDoc^.IsObject then
      ctx := ctxDoc^.GetValueOrNull('arguments')
    else
      raise EMcpInvalidParams.CreateU('completion/complete context must be an object');

  target := nil;
  if refType = 'ref/prompt' then
  begin
    refName := refDoc^.U['name'];
    fSafe.Lock;
    try
      if not fPrompts.FindAndCopy(refName, prompt) then
        prompt := nil;
    finally
      fSafe.UnLock;
    end;
    if prompt = nil then
      // "Invalid prompt name: -32602"
      raise EMcpInvalidParams.CreateUtf8('Prompt not found: %', [refName]);
    Supports(prompt, IMcpCompletable, target);
  end
  else if refType = 'ref/resource' then
  begin
    refName := refDoc^.U['uri'];
    fSafe.Lock;
    try
      if not fTemplates.FindAndCopy(refName, tpl) then
        tpl := nil;
    finally
      fSafe.UnLock;
    end;
    if tpl = nil then
      raise EMcpInvalidParams.CreateUtf8('Resource template not found: %',
        [refName]);
    Supports(tpl, IMcpCompletable, target);
  end
  else
    raise EMcpInvalidParams.CreateUtf8(
      'unknown completion ref type %: MCP defines ref/prompt and ref/resource',
      [refType]);

  values := nil;
  // A prompt or template that offers no completion is not an error: it simply
  // has nothing to suggest, and an empty values array says exactly that.
  if target <> nil then
    values := target.Complete(argName, argValue, ctx, aAuthCtx);

  total := length(values);
  // "Maximum 100 items per response" — enforced HERE, not trusted to the
  // implementation: a handler returning more would otherwise put an
  // over-long response on the wire and violate the spec on its behalf.
  truncated := total > MCP_COMPLETION_MAX_VALUES;
  arr.InitArray([], JSON_FAST);
  for i := 0 to total - 1 do
  begin
    if i >= MCP_COMPLETION_MAX_VALUES then
      break;
    arr.AddItem(RawUtf8ToVariant(values[i]));
  end;

  completion.InitObject(['values', variant(arr)], JSON_FAST);
  // total/hasMore are optional; report them because we know both exactly
  completion.AddValue('total', total);
  completion.AddValue('hasMore', truncated);
  result := _ObjFast(['completion', variant(completion)]);
end;

function TMcpServer.ListTools(const aParams: variant): variant;
var
  doc, toolsList: TDocVariantData;
  names: TRawUtf8DynArray;
  tool: IMcpTool;
  cursor, nextCursor: RawUtf8;
  first, last, i: PtrInt;
  hasCursor: boolean;
begin
  names := SortedToolNames;
  hasCursor := McpRequestCursor(aParams, cursor);
  McpPageRange(names, cursor, hasCursor, fListPageSize, first, last, nextCursor);

  doc.InitObject([], JSON_FAST);
  toolsList.InitArray([], JSON_FAST);
  for i := first to last do
  begin
    // Re-resolve under the lock per entry: a tool unregistered between the
    // snapshot and here simply drops out of this page rather than raising.
    fSafe.Lock;
    try
      if not fTools.FindAndCopy(names[i], tool) then
        tool := nil;
    finally
      fSafe.UnLock;
    end;
    if tool = nil then
      continue;
    // fresh variant per entry — see ListPrompts for why reuse leaks
    toolsList.AddItem(_ObjFast([
      'name', names[i],
      'description', tool.GetDescription,
      'inputSchema', tool.GetInputSchema]));
  end;

  doc.AddValue('tools', variant(toolsList));
  if nextCursor <> '' then
    doc.AddValue(MCP_RESULT_NEXT_CURSOR, RawUtf8ToVariant(nextCursor));
  result := variant(doc);
end;

function TMcpServer.ListResources(const aParams: variant): variant;
var
  doc, resourcesList: TDocVariantData;
  uris: TRawUtf8DynArray;
  res: IMcpResource;
  cursor, nextCursor: RawUtf8;
  first, last, i: PtrInt;
  hasCursor: boolean;
begin
  uris := SortedResourceUris;
  hasCursor := McpRequestCursor(aParams, cursor);
  McpPageRange(uris, cursor, hasCursor, fListPageSize, first, last, nextCursor);

  doc.InitObject([], JSON_FAST);
  resourcesList.InitArray([], JSON_FAST);
  for i := first to last do
  begin
    fSafe.Lock;
    try
      if not fResources.FindAndCopy(uris[i], res) then
        res := nil;
    finally
      fSafe.UnLock;
    end;
    if res = nil then
      continue;
    // fresh variant per entry — see ListPrompts for why reuse leaks
    resourcesList.AddItem(_ObjFast([
      'uri', res.GetUri,
      'name', res.GetName,
      'description', res.GetDescription,
      'mimeType', res.GetMimeType]));
  end;

  doc.AddValue('resources', variant(resourcesList));
  if nextCursor <> '' then
    doc.AddValue(MCP_RESULT_NEXT_CURSOR, RawUtf8ToVariant(nextCursor));
  result := variant(doc);
end;

type
  /// the per-request progress reporter handed to every handler
  // - implementation detail: handlers only ever see IMcpProgressReporter
  // - holds the token from THIS request, so a handler cannot address a token
  //   that belongs to another request ("Progress notifications MUST only
  //   reference tokens that were provided in an active request")
  TMcpProgressReporter = class(TInterfacedObject, IMcpProgressReporter)
  private
    fSink: IMcpNotificationSink;
    fToken: variant;
    fLast: double;
    fHasLast: boolean;
    fWanted: boolean;
    // a tool may report from worker threads of its own; the monotonic check is
    // read-modify-write and would otherwise let two reports interleave into a
    // decreasing pair
    fSafe: TLightLock;
  public
    constructor Create(const aSink: IMcpNotificationSink; const aToken: variant;
      aWanted: boolean);
    function Report(aProgress: double; aTotal: double = -1;
      const aMessage: RawUtf8 = ''): boolean;
    function Wanted: boolean;
  end;

constructor TMcpProgressReporter.Create(const aSink: IMcpNotificationSink;
  const aToken: variant; aWanted: boolean);
begin
  inherited Create;
  fSink := aSink;
  fToken := aToken;
  fWanted := aWanted;
end;

function TMcpProgressReporter.Wanted: boolean;
begin
  // no token means the client did not opt in; no sink means this response is a
  // single buffered JSON object with nowhere to put a notification
  result := fWanted and
            (fSink <> nil);
end;

function TMcpProgressReporter.Report(aProgress, aTotal: double;
  const aMessage: RawUtf8): boolean;
begin
  result := false;
  if not Wanted then
    exit;
  fSafe.Lock;
  try
    // "The progress value MUST increase with each notification": a repeated or
    // going-backwards value is dropped here rather than put on the wire. A
    // client is allowed to trust the increase, and a server that breaks it
    // makes every consumer defend against its own protocol.
    if fHasLast and
       (aProgress <= fLast) then
      exit;
    fLast := aProgress;
    fHasLast := true;
  finally
    fSafe.UnLock;
  end;
  fSink.Send(McpProgressNotification(fToken, aProgress, aTotal, aMessage));
  result := true;
end;

// read one W3C trace context value out of _meta, or '' if it is unusable
// - the three OTel keys are the spec's only unprefixed reserved keys, so they
//   are read by exact name; anything non-string is simply not a trace context
// - a value carrying control characters is dropped rather than passed on: the
//   whole point of these fields is to be forwarded, and a handler that puts a
//   CRLF-bearing value into an outgoing header would splice in a header of the
//   attacker's choosing. Dropping loses a trace id; forwarding loses the
//   integrity of every request that trace touches.
function TraceContextValue(aMeta: PDocVariantData; const aKey: RawUtf8): RawUtf8;
var
  i: PtrInt;
begin
  result := '';
  if aMeta = nil then
    exit;
  i := aMeta^.GetValueIndex(aKey);
  // a non-string is not a trace context: converting e.g. a number to '42' here
  // would invent a traceparent the client never sent
  if (i < 0) or
     not VarIsString(aMeta^.Values[i]) then
    exit;
  VariantToUtf8(aMeta^.Values[i], result);
  for i := 1 to length(result) do
    // C0 covers CR, LF, TAB and the rest; DEL is neither VCHAR (0x21-0x7E)
    // nor obs-text (0x80-0xFF) per RFC 9110, so a handler forwarding it would
    // build an invalid header field - and JSON only bars < 0x20, so it gets here
    if (result[i] < ' ') or
       (result[i] = #$7F) then
    begin
      result := '';
      exit;
    end;
end;

function TMcpServer.CallContext(const aParams: variant; const aMethod: RawUtf8;
  const aAuthCtx: TMcpAuthContext;
  const aSink: IMcpNotificationSink): TMcpCallContext;
var
  doc, meta: PDocVariantData;
  i: PtrInt;
  progressToken: variant;
  wantsProgress: boolean;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  result.Method := aMethod;
  result.Auth := aAuthCtx;
  doc := _Safe(aParams);
  // inputResponses and requestState sit directly in params, NOT in _meta:
  // _meta is the protocol's own envelope, these two are request payload.
  // Both are typed on the wire, and a handler must not have to defend against
  // a client that sends something else: an InputResponses is an object, and a
  // requestState is the string this server handed out — accepting a number
  // here would silently stringify it and hand the handler a state it never
  // issued. Anything else is Invalid params, before any handler runs.
  i := doc^.GetValueIndex(MCP_PARAM_INPUT_RESPONSES);
  if i >= 0 then
  begin
    if not _Safe(doc^.Values[i])^.IsObject then
      raise EMcpInvalidParams.CreateUtf8('% must be a JSON object',
        [MCP_PARAM_INPUT_RESPONSES]);
    result.InputResponses := doc^.Values[i];
    result.HasInputResponses := true;
  end;
  i := doc^.GetValueIndex(MCP_PARAM_REQUEST_STATE);
  if i >= 0 then
  begin
    if not VarIsString(doc^.Values[i]) then
      raise EMcpInvalidParams.CreateUtf8('% must be a string',
        [MCP_PARAM_REQUEST_STATE]);
    VariantToUtf8(doc^.Values[i], result.RequestState);
    result.HasRequestState := true;
  end;
  wantsProgress := false;
  SetVariantNull(progressToken);
  if doc^.GetAsDocVariant('_meta', meta) then
  begin
    result.ClientCapabilities :=
      meta^.GetValueOrDefault(MCP_META_CLIENT_CAPABILITIES, Null);
    // W3C trace context: read verbatim, but only if forwardable (see below)
    result.Trace.TraceParent := TraceContextValue(meta, MCP_META_TRACEPARENT);
    result.Trace.TraceState := TraceContextValue(meta, MCP_META_TRACESTATE);
    result.Trace.Baggage := TraceContextValue(meta, MCP_META_BAGGAGE);
    // "Progress tokens MUST be a string or integer value" — anything else is
    // not an opt-in, and echoing e.g. an object back in every notification
    // would produce messages no client can correlate
    i := meta^.GetValueIndex(MCP_META_PROGRESS_TOKEN);
    if i >= 0 then
    begin
      progressToken := meta^.Values[i];
      wantsProgress := VarIsString(progressToken) or
                       (TVarData(progressToken).VType in
                          [varInteger, varInt64, varLongWord, varSmallint,
                           varShortInt, varByte, varWord]);
      if not wantsProgress then
        SetVariantNull(progressToken);
    end;
  end;
  // always assigned: a handler should never need a nil check to report progress
  result.Progress := TMcpProgressReporter.Create(aSink, progressToken,
    wantsProgress);
end;

procedure TMcpServer.ValidateInputRequests(const aInputRequests: variant;
  const aRequestState: RawUtf8; aMethod: TMcpMethod;
  const aClientCapabilities: variant);
var
  requests, entry, caps: PDocVariantData;
  i, k: PtrInt;
  m: RawUtf8;
begin
  // "Servers MUST NOT send InputRequiredResult responses on any other client
  // requests" than prompts/get, resources/read and tools/call. Asking for input
  // from tools/list would produce a result no conforming client acts on.
  if not (aMethod in [mcpToolsCall, mcpResourcesRead, mcpPromptsGet]) then
    raise EMcpException.CreateU('An InputRequiredResult is only allowed on ' +
      'tools/call, resources/read and prompts/get');

  requests := _Safe(aInputRequests);
  // "Servers MUST include at least one of inputRequests or requestState in
  // every InputRequiredResult" — otherwise the client learns nothing and can
  // only retry the identical request, forever.
  if (aRequestState = '') and
     not (requests^.IsObject and (requests^.Count > 0)) then
    raise EMcpException.CreateU('An InputRequiredResult needs at least one of ' +
      'inputRequests or requestState');
  if not requests^.IsObject then
  begin
    // Only a genuinely absent value means "requestState-only". A present but
    // wrong-shaped one (an array, a string) would be dropped by
    // InputRequiredResult, and the client would retry without the input the
    // handler is waiting for — an endless round trip instead of a loud defect.
    if not VarIsVoid(aInputRequests) then
      raise EMcpException.CreateU('inputRequests must be a JSON object ' +
        'mapping server-assigned identifiers to request objects');
    exit;
  end;

  caps := _Safe(aClientCapabilities);
  for i := 0 to requests^.Count - 1 do
  begin
    entry := _Safe(requests^.Values[i]);
    if not (entry^.IsObject and entry^.GetAsRawUtf8('method', m)) then
      raise EMcpException.CreateUtf8(
        'inputRequests["%"] must be an object with a method', [requests^.Names[i]]);
    k := 0;
    while (k <= high(MCP_INPUT_METHODS)) and
          (MCP_INPUT_METHODS[k] <> m) do
      inc(k);
    if k > high(MCP_INPUT_METHODS) then
      raise EMcpException.CreateUtf8(
        'inputRequests["%"] asks for %, which is not one of the three allowed ' +
        'server-to-client requests', [requests^.Names[i], m]);
    // "Servers MUST NOT send an inputRequests that the client has not declared
    // support for in its capabilities." Enforced here rather than trusting the
    // handler: the capabilities are protocol state, and this is the last point
    // where the violation can still be turned into the error the spec reserved
    // for it instead of a response the client cannot answer.
    if caps^.GetValueIndex(MCP_INPUT_CAPABILITIES[k]) < 0 then
      raise EMcpInputCapabilityMissing.CreateCapability(MCP_INPUT_CAPABILITIES[k], m);
  end;
end;

procedure TMcpServer.CheckNotStarted(const aWhat: RawUtf8);
begin
  if fActive then
    raise EMcpException.CreateUtf8('% must be set before Start: authorization ' +
      'is startup configuration, and changing it under live requests would ' +
      'have some of them run against the old value and some against the new',
      [aWhat]);
end;

procedure TMcpServer.SetTokenVerifier(const aVerifier: IMcpTokenVerifier);
begin
  CheckNotStarted('TokenVerifier');
  fTokenVerifier := aVerifier;
end;

procedure TMcpServer.SetAuthResource(const aResource: RawUtf8);
begin
  CheckNotStarted('AuthResource');
  fAuthResource := aResource;
end;

procedure TMcpServer.SetScopesSupported(const aScopes: TRawUtf8DynArray);
var
  i: PtrInt;
begin
  CheckNotStarted('ScopesSupported');
  for i := 0 to high(aScopes) do
    if aScopes[i] = 'offline_access' then
      // "MCP Servers (Protected Resources) SHOULD NOT include offline_access in
      // WWW-Authenticate scope or Protected Resource Metadata scopes_supported,
      // as refresh tokens are not a resource requirement." Refusing it here
      // beats documenting it: this list is copied into config files.
      raise EMcpException.CreateU('offline_access is a client concern and must ' +
        'not be advertised in scopes_supported');
  fScopesSupported := aScopes;
end;

function TMcpServer.IsProtected: boolean;
begin
  result := fTokenVerifier <> nil;
end;

function TMcpServer.ProtectedResourceMetadata: RawUtf8;
var
  doc, arr: TDocVariantData;
begin
  doc.InitObject([], JSON_FAST);
  // `resource` is the only REQUIRED member: it is the canonical URI clients put
  // in the RFC 8707 `resource` parameter, so it MUST equal what we validate
  // audiences against — publishing anything else would have clients obtain
  // tokens this server then rejects.
  doc.AddValue('resource', fAuthResource);
  // arr is reused for three arrays: each is cleared once doc holds it, since
  // a second Init* would drop the first one's arrays unreleased (issue #2)
  if fAuthorizationServers <> nil then
  begin
    arr.InitArrayFrom(fAuthorizationServers, JSON_FAST);
    doc.AddValue('authorization_servers', variant(arr));
    arr.Clear;
  end;
  if fScopesSupported <> nil then
  begin
    arr.InitArrayFrom(fScopesSupported, JSON_FAST);
    doc.AddValue('scopes_supported', variant(arr));
    arr.Clear;
  end;
  // we read the token from the Authorization header and nowhere else: "Access
  // tokens MUST NOT be included in the URI query string"
  arr.InitArray(['header'], JSON_FAST);
  doc.AddValue('bearer_methods_supported', variant(arr));
  arr.Clear;
  result := doc.ToJson;
end;

function TMcpServer.AuthChallenge(aResult: TMcpTokenResult;
  const aScope: RawUtf8): RawUtf8;
var
  metadataUrl: RawUtf8;
begin
  result := 'Bearer';
  // RFC 6750 §3: the `error` parameter belongs in the challenge itself, not only
  // in a response body. A client acts on WWW-Authenticate — told nothing, it
  // cannot tell "fetch a fresh token" (invalid_token) from "ask for more scope"
  // (insufficient_scope) and has no reason to retry at all.
  // - mtrMissing is the ONE case that stays silent: "If the request lacks any
  //   authentication information … the resource server SHOULD NOT include an
  //   error code" (§3.1). Nothing was presented, so nothing was rejected — the
  //   bare challenge IS the message. MCP_TOKEN_ERROR still names invalid_request
  //   for the JSON body, which is our own diagnostic, not the RFC's challenge.
  if (aResult <> mtrMissing) and
     (MCP_TOKEN_ERROR[aResult] <> '') then
    result := result + ' error="' + MCP_TOKEN_ERROR[aResult] + '",';
  // resource_metadata points at the document that names the authorization
  // server — without it a client that has never seen this server has no way to
  // find out where to authenticate, which is the whole point of the challenge.
  // Advertised only when a URL can actually be built: pointing a client at a
  // location that does not exist is worse than staying silent, because it
  // spends a round trip to learn nothing.
  metadataUrl := McpResourceMetadataUrl(fAuthResource);
  if metadataUrl <> '' then
    result := result + ' resource_metadata="' + metadataUrl + '",';
  if aScope <> '' then
    result := result + ' scope="' + aScope + '",'
  else if fScopesSupported <> nil then
    result := result + ' scope="' + RawUtf8ArrayToCsv(fScopesSupported, ' ') + '",';
  if result[length(result)] = ',' then
    SetLength(result, length(result) - 1);
end;

function TMcpServer.AuthHttpStatus(aResult: TMcpTokenResult): integer;
begin
  case aResult of
    mtrValid:
      result := HTTP_MCP_SUCCESS;
    mtrInsufficientScope:
      // "403 Forbidden — Invalid scopes or insufficient permissions"
      result := HTTP_MCP_FORBIDDEN;
  else
    // everything else is "Authorization required or token invalid" — including
    // a wrong audience: such a token is not weak here, it is not ours at all
    result := HTTP_MCP_UNAUTHORIZED;
  end;
end;

function TMcpServer.Authorize(const aAuthorizationHeader: RawUtf8;
  out aAuthCtx: TMcpAuthContext): TMcpTokenResult;
begin
  result := AuthorizeToken(McpBearerToken(aAuthorizationHeader), aAuthCtx);
end;

function TMcpServer.AuthorizeToken(const aToken: RawUtf8;
  out aAuthCtx: TMcpAuthContext): TMcpTokenResult;
var
  verifier: IMcpTokenVerifier;
begin
  Finalize(aAuthCtx);
  FillCharFast(aAuthCtx, SizeOf(aAuthCtx), 0);
  // read the interface into a local: an embedder may swap the verifier at any
  // moment, and half of this function running against each one is worse than
  // either. The local also keeps the instance alive for the call.
  verifier := fTokenVerifier;
  if verifier = nil then
  begin
    result := mtrValid; // authorization is OPTIONAL and not switched on here
    exit;
  end;
  if fAuthResource = '' then
    // Fail CLOSED. Without a canonical URI the audience check is undefined, and
    // "MUST only accept tokens specifically intended for themselves" cannot be
    // satisfied — accepting everything would be the one unacceptable reading.
    raise EMcpException.CreateU('AuthResource must be set before a ' +
      'TokenVerifier: there is no audience to validate against otherwise');
  if aToken = '' then
  begin
    result := mtrMissing;
    exit;
  end;
  try
    result := verifier.VerifyToken(aToken, fAuthResource, aAuthCtx);
  except
    on E: Exception do
    begin
      // FOREIGN code, and it can fail for reasons that have nothing to do
      // with this token (a database down, a JWKS endpoint timing out). Two
      // things must not happen then.
      // It must not leave as an exception: mORMot renders class name and
      // message into the 500 body (ProcessErrorMessage), so a DB-backed
      // verifier would hand an UNAUTHENTICATED caller its error text - and on
      // the deferred streamable path it escapes into the connection's OnRead,
      // which has no handler of its own and skips the AfterWrite cleanup
      // (the fCurrentProcess counter then never comes back down).
      // And it must not read as permission: a verifier that could not answer
      // has authorized nobody. Refuse, and keep the reason on THIS side of the
      // wire - the caller learns nothing beyond the 401.
      TSynLog.Add.Log(sllWarning, 'AuthorizeToken: verifier raised %: %',
        [E.ClassType, E.Message], self);
      result := mtrInvalid;
    end;
  end;
  if result <> mtrValid then
  begin
    // Never hand a partially filled context to a caller that only checks the
    // context: a verifier may have written a principal before rejecting.
    // Finalize first — the record holds managed fields, and zeroing them
    // without releasing would leak every rejected request.
    Finalize(aAuthCtx);
    FillCharFast(aAuthCtx, SizeOf(aAuthCtx), 0);
  end;
end;

function TMcpServer.CapabilityError(const aRequestId: variant;
  aError: EMcpInputCapabilityMissing): RawUtf8;
var
  caps: TDocVariantData;
begin
  caps.InitArrayFrom(aError.Capabilities, JSON_FAST);
  // "the server MUST return a MissingRequiredClientCapabilityError (-32021)
  // whose data.requiredCapabilities lists the missing capabilities". The
  // message alone is not machine-readable, and a client that cannot tell WHICH
  // capability to add can only fail the same way on every retry.
  result := fProcessor.CreateError(aRequestId,
    MCP_ERROR_MISSING_CLIENT_CAPABILITY, StringToUtf8(aError.Message),
    _ObjFast(['requiredCapabilities', variant(caps)]));
end;

function TMcpServer.InputRequiredResult(const aInputRequests: variant;
  const aRequestState: RawUtf8): variant;
var
  doc: TDocVariantData;
begin
  // Both fields are optional individually (ValidateInputRequests has already
  // established that at least one is there), so each is emitted only when set:
  // an empty `inputRequests: {}` would tell a client to gather nothing and
  // retry, which is not what a handler that only passes state along means.
  doc.InitObject([], JSON_FAST);
  if _Safe(aInputRequests)^.IsObject then
    doc.AddValue('inputRequests', aInputRequests);
  if aRequestState <> '' then
    doc.AddValue(MCP_PARAM_REQUEST_STATE, RawUtf8ToVariant(aRequestState));
  result := variant(doc);
end;

const
  MCP_MSG_ARGUMENTS_NOT_OBJECT =
    'Invalid params for tools/call: ''arguments'' must be an object';

// the `arguments` member of tools/call params: optional, but an object when
// present ({[key: string]: unknown} in schema.mdx CallToolRequestParams)
// - the key is matched case-sensitively, as JSON keys are: "Arguments" is
//   another member, and a case-insensitive lookup could pick it first and let
//   a malformed `arguments` through (or refuse a valid one)
// - returns false if the member is present and not an object, which does not
//   satisfy the CallToolRequest schema (-32602, not a tool error); aArgs is
//   Null when the member is absent
// - Preflight, ExecuteToolCall and McpValidateParamHeaders all read it here,
//   so the header check, a streaming hook and the tool see the same value
function McpToolCallArguments(aParams: PDocVariantData;
  out aArgs: variant): boolean;
var
  idx: PtrInt;
begin
  result := true;
  aArgs := Null;
  if aParams = nil then
    exit;
  idx := aParams^.GetValueIndex('arguments', 9, {casesensitive=}true);
  if idx < 0 then
    exit;
  aArgs := aParams^.Values[idx];
  result := _Safe(aArgs)^.IsObject;
end;

function TMcpServer.ExecuteToolCall(const aParams: variant;
  const aContext: TMcpCallContext): variant;
var
  doc: PDocVariantData;
  toolName: RawUtf8;
  args: variant;
  tool: IMcpTool;
  interactive: IMcpInteractiveTool;
begin
  // Single-argument _Safe, for the reason spelled out in GetPrompt above:
  // the two-argument overload leaves `doc` unset when it returns false, and
  // `params` is absent on exactly the path Preflight skips - a notification
  // (no id) is dispatched without the scalar-params guard, so the
  // dereference below ran against an unset pointer.
  doc := _Safe(aParams);
  if not doc^.GetAsRawUtf8('name', toolName) then
    raise EMcpInvalidParams.CreateU('Missing tool name in tools/call');

  // Preflight refuses a non-object `arguments` already; checked again here
  // for a notification, which Preflight lets through. It used to reach the
  // tool, which read a scalar as '{}' and ran a tool without required
  // parameters as if no arguments had been sent.
  if not McpToolCallArguments(doc, args) then
    raise EMcpInvalidParams.CreateU(MCP_MSG_ARGUMENTS_NOT_OBJECT);

  fSafe.Lock;
  try
    if not fTools.FindAndCopy(toolName, tool) then
      // -32602, not -32603: naming something that does not exist is bad input,
      // not a server failure (and -32002 was removed in 2026-07-28)
      raise EMcpInvalidParams.CreateUtf8('Tool not found: %', [toolName]);
  finally
    fSafe.UnLock;
  end;

  // A tool that opted into Multi Round-Trip Requests gets the full context;
  // every other tool keeps the two-argument call it was written against.
  if Supports(tool, IMcpInteractiveTool, interactive) then
    result := interactive.ExecuteInteractive(args, aContext)
  else
    result := tool.Execute(args, aContext.Auth);
end;

function TMcpServer.ReadFromTemplate(const aUri: RawUtf8;
  const aContext: TMcpCallContext; out aContent, aMimeType: RawUtf8): boolean;
var
  uris: TRawUtf8DynArray;
  tpl: IMcpResourceTemplate;
  expandable: IMcpExpandableResourceTemplate;
  vars: variant;
  i: PtrInt;
begin
  result := false;
  // Deterministic order (SortedTemplateUris), so two templates that both match
  // a URI always resolve to the SAME one. Registry iteration order would make
  // that a coin toss and the resulting bug unreproducible.
  uris := SortedTemplateUris;
  for i := 0 to high(uris) do
  begin
    fSafe.Lock;
    try
      if not fTemplates.FindAndCopy(uris[i], tpl) then
        tpl := nil;
    finally
      fSafe.UnLock;
    end;
    if (tpl = nil) or
       // only a template that can actually serve its URIs takes part: a plain
       // advertisement must keep answering -32602, not an empty success
       not Supports(tpl, IMcpExpandableResourceTemplate, expandable) then
      continue;
    if not McpMatchUriTemplate(uris[i], aUri, vars) then
      continue;
    // ReadExpanded may still raise EMcpInvalidParams: matching the shape of a
    // URI is not proof that what it names exists
    aContent := expandable.ReadExpanded(aUri, vars, aContext);
    aMimeType := tpl.GetMimeType;
    result := true;
    exit;
  end;
end;

function TMcpServer.ExecuteResourceRead(const aParams: variant;
  const aContext: TMcpCallContext): variant;
var
  doc: PDocVariantData;
  uri, content, mimeType: RawUtf8;
  resource: IMcpResource;
  interactive: IMcpInteractiveResource;
  result_doc, contentsList, contentItem: TDocVariantData;
begin
  // Same as ExecuteToolCall above: the two-argument overload also swallowed
  // the missing-uri error whenever `params` was not an object.
  doc := _Safe(aParams);
  if not doc^.GetAsRawUtf8('uri', uri) then
    raise EMcpInvalidParams.CreateU('Missing uri in resources/read');

  fSafe.Lock;
  try
    if not fResources.FindAndCopy(uri, resource) then
      resource := nil;
  finally
    fSafe.UnLock;
  end;

  if resource <> nil then
  begin
    mimeType := resource.GetMimeType;
    if Supports(resource, IMcpInteractiveResource, interactive) then
      content := interactive.ReadInteractive(aContext)
    else
      content := resource.Read;
  end
  else if not ReadFromTemplate(uri, aContext, content, mimeType) then
    // -32602: the dedicated "resource not found" code (-32002) was removed
    // in 2026-07-28 — an unknown URI is Invalid params like any other
    raise EMcpInvalidParams.CreateUtf8('Resource not found: %', [uri]);

  // Build response
  result_doc.InitObject([], JSON_FAST);
  contentsList.InitArray([], JSON_FAST);

  contentItem.InitObject([
    'uri', uri,
    'mimeType', mimeType,
    'text', content
  ], JSON_FAST);

  contentsList.AddItem(variant(contentItem));
  result_doc.AddValue('contents', variant(contentsList));
  
  result := variant(result_doc);
end;

function TMcpServer.FinalizeHookResponse(const aResponseJson,
  aRequestJson: RawUtf8): RawUtf8;
var
  doc, req: TDocVariantData;
  params: PDocVariantData;
  idx: PtrInt;
  res: variant;
  method, resultType: RawUtf8;
  m: TMcpMethod;
  personalized: boolean;
begin
  result := aResponseJson;
  if aResponseJson = '' then
    exit;
  req.InitJson(aRequestJson, JSON_FAST);
  method := req.U['method'];
  m := McpMethodFromName(method);
  // A hook answers the SAME request the dispatcher would have, so it inherits
  // the same rules — including the MRTR ones. Deriving both from the request
  // body (rather than being handed a method name) is what keeps a hook from
  // quietly bypassing them; that has now happened twice in this transport.
  personalized := (m in [mcpToolsCall, mcpResourcesRead, mcpPromptsGet]) and
                  req.GetAsDocVariant('params', params) and
                  ((params^.GetValueIndex(MCP_PARAM_INPUT_RESPONSES) >= 0) or
                   (params^.GetValueIndex(MCP_PARAM_REQUEST_STATE) >= 0));

  // JSON_FAST_FLOAT: doc is written back out below, and the default options
  // would turn a float they cannot hold in currency (0.0809461) into a STRING -
  // against the tool's own outputSchema (issue #2, see ParseRequest). req above
  // only answers "which method, which params", so it can stay as it is.
  doc.InitJson(aResponseJson, JSON_FAST_FLOAT);
  idx := doc.GetValueIndex('result');
  if idx < 0 then
    exit; // an error response — nothing to stamp
  res := doc.Values[idx];
  // Respect a resultType the hook set itself: a hook may legitimately answer a
  // Multi Round-Trip Request, and overwriting `input_required` with `complete`
  // would hand the client a "finished" result still carrying inputRequests —
  // which it would never look at, so the round trip would silently stall.
  if not _Safe(res)^.GetAsRawUtf8('resultType', resultType) or
     (resultType <> MCP_RESULT_INPUT_REQUIRED) then
  begin
    resultType := MCP_RESULT_COMPLETE;
    AddCacheHints(res, m, personalized);
  end;
  doc.Values[idx] := fProcessor.FinalizeResult(res, resultType);
  result := doc.ToJson;
end;

function TMcpServer.PreflightRequest(const aRequestJson: RawUtf8;
  out aErrorJson: RawUtf8; out aHttpStatus: integer): boolean;
var
  method: RawUtf8;
  params, requestId: variant;
begin
  result := Preflight(aRequestJson, method, params, requestId,
    aErrorJson, aHttpStatus);
end;

function TMcpServer.Preflight(const aRequestJson: RawUtf8;
  out aMethod: RawUtf8; out aParams, aRequestId: variant;
  out aErrorJson: RawUtf8; out aHttpStatus: integer): boolean;
var
  metaError: TMcpError;
  args: variant;
begin
  result := false;
  aErrorJson := '';
  aMethod := '';
  aParams := Null;
  aRequestId := Null;
  aHttpStatus := HTTP_MCP_BAD_REQUEST;

  if not fActive then
  begin
    aErrorJson := fProcessor.CreateError(Null, JSONRPC_INTERNAL_ERROR,
      'Server not active');
    aHttpStatus := HTTP_MCP_SERVER_ERROR;
    exit;
  end;

  // Parse request: a body that is no JSON at all is a Parse error (-32700), a
  // malformed envelope (missing or wrong jsonrpc / scalar params / an id that
  // is null or neither string nor integer) an Invalid Request (-32600). Both
  // answer with "id": null (we could not reliably extract one), never dispatch.
  case fProcessor.ParseRequestEx(aRequestJson, aMethod, aParams, aRequestId) of
    mrpParseError:
      begin
        aErrorJson := fProcessor.CreateError(Null, JSONRPC_PARSE_ERROR,
          'Parse error');
        exit;
      end;
    mrpInvalidRequest:
      begin
        aErrorJson := fProcessor.CreateError(Null, JSONRPC_INVALID_REQUEST,
          'Invalid JSON-RPC request');
        exit;
      end;
  end;

  // Notifications are exempt from everything below: the per-request _meta is
  // specified for requests, an unknown notification is silently ignored per
  // JSON-RPC, and there is no response to carry an error in anyway.
  // VarIsEmptyOrNull, not VarIsVoid: ParseRequestEx leaves the id Null only
  // when the member is ABSENT, while VarIsVoid also takes the valid string id
  // "" for "no id" - such a request went unanswered
  if VarIsEmptyOrNull(aRequestId) then
  begin
    aHttpStatus := HTTP_MCP_SUCCESS;
    result := true;
    exit;
  end;

  // Every request must carry its protocol version and client capabilities:
  // stateless means there is no earlier handshake that could have supplied them
  if not fProcessor.ValidateRequestMeta(aParams, metaError) then
  begin
    aErrorJson := fProcessor.CreateError(aRequestId, metaError.Code,
      metaError.Message, metaError.Data);
    exit; // 400 — both -32602 and -32022 are "modern JSON-RPC errors" the spec
  end;    // tells clients to recognize on a 400 before falling back to legacy

  // An unimplemented method MUST be 404 (not 400), so a client can tell it
  // apart from a request this server refused to accept.
  if McpMethodFromName(aMethod) = mcpUnknown then
  begin
    aErrorJson := fProcessor.CreateError(aRequestId, JSONRPC_METHOD_NOT_FOUND,
      'Method not found: ' + aMethod);
    aHttpStatus := HTTP_MCP_NOT_FOUND;
    exit;
  end;

  // A tools/call whose `arguments` is not an object breaks the CallToolRequest
  // schema: refused here, before any dispatch, so a streaming hook never
  // handles it either. -32602 is an application outcome with no status of its
  // own (McpHttpStatus), hence 200.
  if (McpMethodFromName(aMethod) = mcpToolsCall) and
     not McpToolCallArguments(_Safe(aParams), args) then
  begin
    aErrorJson := fProcessor.CreateError(aRequestId, JSONRPC_INVALID_PARAMS,
      MCP_MSG_ARGUMENTS_NOT_OBJECT);
    aHttpStatus := HTTP_MCP_SUCCESS;
    exit;
  end;

  aHttpStatus := HTTP_MCP_SUCCESS;
  result := true;
end;

function TMcpServer.ExecuteRequest(const aRequestJson: RawUtf8): RawUtf8;
var
  anonymous: TMcpAuthContext;
begin
  // No caller identity: stays fail-closed, which is what stdio and in-process
  // dispatch get. An HTTP transport MUST use the overload below instead — its
  // token check would otherwise be decorative.
  FillCharFast(anonymous, SizeOf(anonymous), 0);
  result := ExecuteRequest(aRequestJson, anonymous);
end;

function TMcpServer.ExecuteRequest(const aRequestJson: RawUtf8;
  const aAuthCtx: TMcpAuthContext): RawUtf8;
var
  ignored: RawUtf8;
begin
  // stdio and in-process callers have no HTTP status to set, so a scope refusal
  // can only reach them as the JSON-RPC error the third overload also produces
  result := ExecuteRequest(aRequestJson, aAuthCtx, ignored);
end;

function TMcpServer.ExecuteRequest(const aRequestJson: RawUtf8;
  const aAuthCtx: TMcpAuthContext; out aScopeChallenge: RawUtf8;
  const aSink: IMcpNotificationSink): RawUtf8;
var
  method: RawUtf8;
  params, requestId, resultData: variant;
  callCtx: TMcpCallContext;
  isNotification, personalized: boolean;
  status: integer;
  m: TMcpMethod;
begin
  // Single validation gate, shared with the transports: whatever Preflight
  // rejects never reaches a handler, here or anywhere else. It hands the parsed
  // request back, so the body is parsed exactly once per dispatch.
  aScopeChallenge := '';
  if not Preflight(aRequestJson, method, params, requestId, result, status) then
    exit;
  isNotification := VarIsEmptyOrNull(requestId); // "" is an id (see Preflight)
  m := McpMethodFromName(method);

  personalized := false;

  try
    // INSIDE the try: CallContext type-checks the MRTR retry fields and raises
    // EMcpInvalidParams on a malformed one. Building it before the try would
    // let that escape into the HTTP worker, which has no handler for it.
    callCtx := CallContext(params, method, aAuthCtx, aSink);
    // A request carrying MRTR retry fields produced a caller-specific answer.
    // Presence decides, not content — VarIsVoid() considers an EMPTY object
    // void, so testing the value would let `inputResponses: {}` be cached as
    // shareable. Only the two methods that may take part in a round trip
    // count: retry fields elsewhere are meaningless and must not degrade
    // their cacheability.
    personalized := (m in [mcpToolsCall, mcpResourcesRead, mcpPromptsGet]) and
                    (callCtx.HasRequestState or callCtx.HasInputResponses);

    // Dispatch to handler — any handler/tool exception is mapped to a JSON-RPC
    // error below, so it never escapes into the HTTP worker.
    case m of
      mcpDiscover:
        resultData := fProcessor.HandleDiscover;
      mcpToolsList:
        resultData := ListTools(params);
      mcpToolsCall:
        resultData := ExecuteToolCall(params, callCtx);
      mcpResourcesList:
        resultData := ListResources(params);
      mcpResourcesRead:
        resultData := ExecuteResourceRead(params, callCtx);
      mcpResourcesTemplatesList:
        resultData := ListResourceTemplates(params);
      mcpPromptsList:
        resultData := ListPrompts(params);
      mcpPromptsGet:
        resultData := GetPrompt(params, callCtx);
      mcpCompletionComplete:
        resultData := CompleteArgument(params, callCtx.Auth);
      mcpSubscriptionsListen:
        // Only a streaming transport can serve this: it is a long-lived
        // response stream, not a request/response. The Streamable HTTP
        // transport intercepts it before we get here; reaching this point
        // means the caller is stdio or the plain HTTP transport, where the
        // honest answer is "not available", NOT the empty success response
        // this would otherwise fall through to.
        raise EMcpMethodNotFound.CreateU('subscriptions/listen requires a ' +
          'streaming transport and is not available on this one');
    else
      // only reachable for a notification: Preflight turned every unknown
      // *request* method into -32601 before we got here
      resultData := Null;
    end;

    // Create success response (unless notification)
    if isNotification then
      result := ''
    else
    begin
      // caching hints belong on the complete result, before it is finalized
      AddCacheHints(resultData, m, personalized);
      result := fProcessor.CreateSuccessResponse(requestId, resultData);
    end;

  except
    // A handler asking for more input is not a failure: it is the interim half
    // of a Multi Round-Trip Request. It carries NO caching hints — the spec
    // mandates those only on results with resultType 'complete', and caching an
    // "I need input" answer would make the client re-ask itself forever.
    on E: EMcpInputRequired do
      if isNotification then
        result := ''
      else
        try
          ValidateInputRequests(E.InputRequests, E.RequestState, m,
            callCtx.ClientCapabilities);
          result := fProcessor.CreateSuccessResponse(requestId,
            InputRequiredResult(E.InputRequests, E.RequestState),
            MCP_RESULT_INPUT_REQUIRED);
        except
          on C: EMcpInputCapabilityMissing do
            result := CapabilityError(requestId, C);
          on V: Exception do
            // our own handler built something the spec forbids: that is a
            // server defect, and -32603 is what says so
            result := fProcessor.CreateError(requestId, JSONRPC_INTERNAL_ERROR,
              StringToUtf8(V.Message));
        end;
    // Catch EVERY exception (not just ESynException): tools may raise plain
    // Exception, EConvertError, DB/OS errors. Translate to a JSON-RPC error so
    // the transport stays alive and the client gets a well-formed response.
    // A per-operation scope refusal. The JSON-RPC error is built either way, so
    // stdio still gets a usable answer; an HTTP transport reads the challenge
    // and answers 403 with it instead, which is what lets a client step up.
    on E: EMcpInsufficientScope do
      if isNotification then
        result := ''
      else
      begin
        aScopeChallenge := E.Scope;
        // the scopes travel in `data` as well, not only in the prose: a client
        // that has to step up needs them machine-readable, and on stdio there
        // is no WWW-Authenticate header to carry them. Space-separated, the
        // same shape RFC 6750 gives them in that header - one format for the
        // caller to parse, not two
        result := fProcessor.CreateError(requestId,
          MCP_ERROR_INSUFFICIENT_SCOPE, StringToUtf8(E.Message),
          _ObjFast(['requiredScopes', E.Scope]));
      end;
    on E: EMcpInputCapabilityMissing do
      if isNotification then
        result := ''
      else
        result := CapabilityError(requestId, E);
    on E: EMcpInvalidParams do
      if isNotification then
        result := ''
      else
        result := fProcessor.CreateError(requestId, JSONRPC_INVALID_PARAMS,
          StringToUtf8(E.Message));
    on E: EMcpMethodNotFound do
      if isNotification then
        result := ''
      else
        result := fProcessor.CreateError(requestId, JSONRPC_METHOD_NOT_FOUND,
          StringToUtf8(E.Message));
    on E: Exception do
      if isNotification then
        result := ''
      else
        result := fProcessor.CreateError(requestId, JSONRPC_INTERNAL_ERROR,
          StringToUtf8(E.Message));
  end;
end;


{ ************ Method Resolution }

function McpMethodFromName(const aMethod: RawUtf8): TMcpMethod;
begin
  // one place decides what this server implements; both PreflightRequest (which
  // must answer 404 for anything else) and the dispatch read it from here
  if aMethod = 'server/discover' then
    result := mcpDiscover
  else if aMethod = 'tools/list' then
    result := mcpToolsList
  else if aMethod = 'tools/call' then
    result := mcpToolsCall
  else if aMethod = 'resources/list' then
    result := mcpResourcesList
  else if aMethod = 'resources/read' then
    result := mcpResourcesRead
  else if aMethod = 'resources/templates/list' then
    result := mcpResourcesTemplatesList
  else if aMethod = 'completion/complete' then
    result := mcpCompletionComplete
  else if aMethod = 'prompts/list' then
    result := mcpPromptsList
  else if aMethod = 'prompts/get' then
    result := mcpPromptsGet
  else if aMethod = 'subscriptions/listen' then
    result := mcpSubscriptionsListen
  else
    result := mcpUnknown;
end;

function McpParseNotificationFilter(const aParams: variant): TMcpNotificationFilter;
var
  filter, uris: PDocVariantData;
  i: PtrInt;
  uri: RawUtf8;
begin
  Finalize(result);
  FillCharFast(result, SizeOf(result), 0);
  if not _Safe(aParams)^.GetAsDocVariant('notifications', filter) or
     not filter^.IsObject then
    exit; // no filter at all: a stream that receives nothing, which is legal
  result.ToolsListChanged := filter^.B['toolsListChanged'];
  result.PromptsListChanged := filter^.B['promptsListChanged'];
  result.ResourcesListChanged := filter^.B['resourcesListChanged'];
  if filter^.GetAsDocVariant('resourceSubscriptions', uris) and
     uris^.IsArray then
    for i := 0 to uris^.Count - 1 do
    begin
      uri := VariantToUtf8(uris^.Values[i]);
      if uri <> '' then
        AddRawUtf8(result.ResourceSubscriptions, uri);
    end;
end;

function McpIsValidExtensionId(const aId: RawUtf8): boolean;
var
  slash, i, labelStart: PtrInt;

  function IsAlpha(c: AnsiChar): boolean;
  begin
    result := ((c >= 'a') and (c <= 'z')) or
              ((c >= 'A') and (c <= 'Z'));
  end;

  function IsAlnum(c: AnsiChar): boolean;
  begin
    result := IsAlpha(c) or
              ((c >= '0') and (c <= '9'));
  end;

begin
  result := false;
  slash := PosExChar('/', aId);
  // MANDATORY prefix: without the slash there is no prefix at all
  if (slash < 2) or
     (slash = length(aId)) then
    exit;
  // prefix: one or more dot-separated labels, each <alpha> [<alnum|->…] <alnum>
  labelStart := 1;
  for i := 1 to slash do
    if (i = slash) or
       (aId[i] = '.') then
    begin
      if i = labelStart then
        exit; // empty label ('a..b/x' or a leading dot)
      if not IsAlpha(aId[labelStart]) then
        exit; // "Labels MUST start with a letter"
      if not IsAlnum(aId[i - 1]) then
        exit; // "…and end with a letter or digit"
      labelStart := i + 1;
    end
    else if not (IsAlnum(aId[i]) or
                 (aId[i] = '-')) then
      exit;
  // name: begins and ends alphanumeric, '-' '_' '.' allowed in between
  if not IsAlnum(aId[slash + 1]) or
     not IsAlnum(aId[length(aId)]) then
    exit;
  for i := slash + 2 to length(aId) - 1 do
    if not (IsAlnum(aId[i]) or
            (aId[i] = '-') or
            (aId[i] = '_') or
            (aId[i] = '.')) then
      exit;
  result := true;
end;

function McpProgressNotification(const aProgressToken: variant;
  aProgress, aTotal: double; const aMessage: RawUtf8): RawUtf8;
var
  params: TDocVariantData;
begin
  params.InitObject([
    MCP_META_PROGRESS_TOKEN, aProgressToken,
    'progress', aProgress], JSON_FAST);
  // total and message are optional: sending `total: -1` would claim an end
  // point that does not exist, and `message: ''` adds a field with no content
  if aTotal >= 0 then
    params.AddValue('total', aTotal);
  if aMessage <> '' then
    params.AddValue('message', RawUtf8ToVariant(aMessage));
  result := ToUtf8(_ObjFast([
    'jsonrpc', '2.0',
    'method', 'notifications/progress',
    'params', variant(params)]));
end;

function McpCheckSchema(const aSchema: variant; aMaxDepth, aMaxNodes: integer;
  out aReason: RawUtf8): boolean;
var
  nodes: integer;
  failed: RawUtf8;

  // a $ref is local when it stays inside this document: '#', '#/$defs/x' or a
  // relative JSON pointer. Anything with a scheme ('http://…', 'file://…') or a
  // leading '//' is an external lookup the consumer must refuse anyway.
  function IsLocalRef(const aRef: RawUtf8): boolean;
  var
    i: PtrInt;
  begin
    result := false;
    if aRef = '' then
      exit;
    if aRef[1] = '#' then
    begin
      result := true;
      exit;
    end;
    if (length(aRef) >= 2) and
       (aRef[1] = '/') and
       (aRef[2] = '/') then
      exit; // protocol-relative: still the network
    // a scheme is <alpha> *( alpha / digit / '+' / '-' / '.' ) ':'
    for i := 1 to length(aRef) do
      if aRef[i] = ':' then
        exit // has a scheme -> not local
      else if not (aRef[i] in ['A'..'Z', 'a'..'z', '0'..'9', '+', '-', '.']) then
        break;
    result := true; // a plain relative pointer, resolved inside the document
  end;

  procedure Walk(aNode: PDocVariantData; aDepth: integer);
  var
    i: PtrInt;
    ref: RawUtf8;
  begin
    if (failed <> '') or
       (aNode = nil) then
      exit;
    inc(nodes);
    if nodes > aMaxNodes then
    begin
      failed := FormatUtf8('schema has more than % subschemas', [aMaxNodes]);
      exit;
    end;
    if aDepth > aMaxDepth then
    begin
      failed := FormatUtf8('schema nests deeper than % levels', [aMaxDepth]);
      exit;
    end;
    if aNode^.IsObject and
       aNode^.GetAsRawUtf8('$ref', ref) and
       not IsLocalRef(ref) then
    begin
      failed := FormatUtf8('$ref "%" points outside the document', [ref]);
      exit;
    end;
    for i := 0 to aNode^.Count - 1 do
      Walk(_Safe(aNode^.Values[i]), aDepth + 1);
  end;

begin
  failed := '';
  nodes := 0;
  Walk(_Safe(aSchema), 1);
  aReason := failed;
  result := failed = '';
end;

function McpIsHeaderToken(const aName: RawUtf8): boolean;
var
  i: PtrInt;
begin
  // RFC 9110 tchar: "!#$%&'*+-.^_`|~" / DIGIT / ALPHA — deliberately spelled out
  // rather than "no control chars", because a space or a colon would produce a
  // header line that splits into something else entirely
  result := false;
  if aName = '' then
    exit;
  for i := 1 to length(aName) do
    case aName[i] of
      '0'..'9', 'A'..'Z', 'a'..'z',
      '!', '#', '$', '%', '&', '''', '*', '+', '-', '.', '^', '_', '`', '|', '~':
        ; // legal
    else
      exit;
    end;
  result := true;
end;

function McpTryDecodeHeaderValue(const aValue: RawUtf8;
  out aDecoded: RawUtf8): boolean;
var
  encoded: RawUtf8;
begin
  result := true;
  if (length(aValue) >= 11) and
     (copy(aValue, 1, 9) = '=?base64?') and
     (copy(aValue, length(aValue) - 1, 2) = '?=') then
  begin
    encoded := copy(aValue, 10, length(aValue) - 11);
    aDecoded := Base64ToBin(encoded);
    // encoded again: Base64ToBin returns '' for an invalid text, but takes any
    // characters for the final padding
    result := BinToBase64(aDecoded) = encoded;
    if not result then
      aDecoded := '';
  end
  else
    aDecoded := aValue;
end;

function McpDecodeHeaderValue(const aValue: RawUtf8): RawUtf8;
var
  decoded: RawUtf8; // not result: it may be the variable passed as aValue
begin
  McpTryDecodeHeaderValue(aValue, decoded);
  result := decoded;
end;

function McpHeaderValue(const aHeaders, aName: RawUtf8): RawUtf8;
begin
  McpFindHeader(aHeaders, aName, result);
end;

function McpFindHeader(const aHeaders, aName: RawUtf8;
  out aValue: RawUtf8): boolean;
var
  p: PUtf8Char;
  len: PtrInt;
begin
  result := false;
  aValue := '';
  if (aHeaders = '') or
     (aName = '') then
    exit;
  // both spellings: a client may or may not put a space after the colon, and
  // FindNameValuePointer matches the literal it is given
  p := FindNameValuePointer(pointer(aHeaders), pointer(aName + ': '), len);
  if p = nil then
    p := FindNameValuePointer(pointer(aHeaders), pointer(aName + ':'), len);
  if p = nil then
    exit;
  FastSetString(aValue, p, len);
  result := true;
end;

// Mcp-Param-<Name>: the tool's own inputSchema decides which arguments are
// mirrored, so this needs the registry — hence aServer rather than a pure
// header/body comparison
function McpValidateParamHeaders(const aHeaders: RawUtf8;
  var aBody: TDocVariantData; aServer: TMcpServer;
  out aErrorMsg: RawUtf8): boolean;
var
  mirrored: TMcpHeaderParamDynArray;
  params, args, node: PDocVariantData;
  i, k, idx: PtrInt;
  headerRaw, headerValue, bodyValue: RawUtf8;
  hasBodyValue, hasHeader: boolean;
  value, argsValue: variant;
  headerNum, bodyNum: Int64;
begin
  result := true;
  if (aServer = nil) or
     not aBody.GetAsDocVariant('params', params) or
     not params^.IsObject then
    exit;
  // an invalid annotation is a server-side definition error; it must not turn
  // every call into a -32020, so a raising collector fails the call loudly
  mirrored := aServer.ToolHeaderParams(params^.U['name']);
  if mirrored = nil then
    exit;
  // the same exact-case member the tool receives (McpToolCallArguments)
  if McpToolCallArguments(params, argsValue) and
     not VarIsEmptyOrNull(argsValue) then
    args := _Safe(argsValue)
  else
    args := nil;
  for i := 0 to high(mirrored) do
  begin
    // walk the exact property path; a missing step means "no value present"
    hasBodyValue := false;
    SetVariantNull(value);
    node := args;
    for k := 0 to high(mirrored[i].Path) do
    begin
      if node = nil then
        break;
      // case-insensitive on purpose, unlike `arguments` itself: the record
      // loader of a typed tool takes "A" for the schema property "a", so the
      // header must be compared with the value the tool will read
      if not FindArgument(node, mirrored[i].Path[k], idx) then
      begin
        aErrorMsg := FormatUtf8('Header mismatch: %% cannot be compared, the ' +
          'argument % was sent more than once', [MCP_PARAM_HEADER_PREFIX,
          mirrored[i].Name, mirrored[i].Path[k]]);
        result := false;
        exit;
      end;
      if idx < 0 then
      begin
        node := nil;
        break;
      end;
      if k = high(mirrored[i].Path) then
      begin
        value := node^.Values[idx];
        // "Parameter value is null -> client MUST omit the header": a null is
        // an absent value here, not an empty string
        hasBodyValue := not VarIsEmptyOrNull(value);
      end
      else
        node := _Safe(node^.Values[idx]);
    end;
    // sent with no value is the empty string, which is a value: a header not
    // sent at all is something else
    hasHeader := McpFindHeader(aHeaders,
      UpperCase(MCP_PARAM_HEADER_PREFIX + mirrored[i].Name), headerRaw);
    if not hasBodyValue then
    begin
      // no value in the body: a header claiming one, be it the empty string, is
      // exactly the split source of truth -32020 exists to prevent
      if hasHeader then
      begin
        aErrorMsg := 'Header mismatch: ' + MCP_PARAM_HEADER_PREFIX +
          mirrored[i].Name + ' was sent but the argument is absent';
        result := false;
        exit;
      end;
      continue;
    end;
    if not hasHeader then
    begin
      aErrorMsg := 'Header mismatch: missing required header ' +
        MCP_PARAM_HEADER_PREFIX + mirrored[i].Name;
      result := false;
      exit;
    end;
    if not McpTryDecodeHeaderValue(headerRaw, headerValue) then
    begin
      aErrorMsg := 'Header mismatch: ' + MCP_PARAM_HEADER_PREFIX +
        mirrored[i].Name + ' is not valid Base64';
      result := false;
      exit;
    end;
    if VarIsEmptyOrNull(value) then
      bodyValue := ''
    else
      bodyValue := VariantToUtf8(value); // integer/boolean -> canonical text
    // "When validating integer parameter values, servers SHOULD compare the
    // header value and the body value NUMERICALLY rather than as strings"
    // - not an empty header: ToInt64 reads it as 0 on a 32-bit target
    if (headerValue <> '') and
       ToInt64(headerValue, headerNum) and
       ToInt64(bodyValue, bodyNum) then
    begin
      if headerNum <> bodyNum then
      begin
        aErrorMsg := 'Header mismatch: ' + MCP_PARAM_HEADER_PREFIX +
          mirrored[i].Name + ' is ''' + headerValue + ''' but the argument is ''' +
          bodyValue + '''';
        result := false;
        exit;
      end;
    end
    else if headerValue <> bodyValue then
    begin
      aErrorMsg := 'Header mismatch: ' + MCP_PARAM_HEADER_PREFIX +
        mirrored[i].Name + ' is ''' + headerValue + ''' but the argument is ''' +
        bodyValue + '''';
      result := false;
      exit;
    end;
  end;
end;

function HasNonJsonControlChar(const aJson: RawUtf8): boolean;
var
  p: PUtf8Char;
  i: PtrInt;
begin
  result := true;
  p := pointer(aJson);
  for i := 0 to length(aJson) - 1 do
    if (p[i] < ' ') and not (p[i] in [#9, #10, #13]) then
      exit;
  result := false;
end;

function McpInitJsonComplete(var aDoc: TDocVariantData; const aJson: RawUtf8;
  aOptions: TDocVariantOptions): boolean;
var
  tmp: TSynTempBuffer;
  endOfJson: AnsiChar;
begin
  result := false;
  include(aOptions, dvoJsonParseDoNotTryCustomVariants);
  if HasNonJsonControlChar(aJson) then
    // callers typically pass a never-initialized local record: give it a
    // defined state before Clear below reads VType (as InitJson would have)
    aDoc.Init(aOptions)
  else
  begin
    // InitJsonInPlace modifies its buffer - parse a private copy, as InitJson
    // does; aEndOfObject receives the first non-blank char after the value
    tmp.Init(aJson);
    try
      endOfJson := #0;
      result := (aDoc.InitJsonInPlace(tmp.buf, aOptions, @endOfJson) <> nil) and
                (endOfJson = #0);
    finally
      tmp.Done;
    end;
  end;
  if not result then
    aDoc.Clear;
end;

function McpIsValidRequestId(const aId: variant): boolean;
begin
  // the types the JSON parser produces for an integer or a string
  case cardinal(VarDataFromVariant(aId)^.VType) of
    varShortInt, varSmallint, varInteger, varInt64,
    varByte, varWord, varLongWord, varWord64,
    {$ifdef HASVARUSTRING} varUString, {$endif HASVARUSTRING}
    varString, varOleStr:
      result := true;
  else
    result := false;
  end;
end;

function McpJsonFailureCode(const aJson: RawUtf8): integer;
begin
  // strict: no comments, no MongoDB extensions; trimmed because IsValidJson
  // wants the value to fill the buffer, and blanks around it are still JSON.
  // HasNonJsonControlChar first: TrimU would strip a leading #1 as a blank.
  if not HasNonJsonControlChar(aJson) and
     IsValidJson(TrimU(aJson), {strict=}true) then
    result := JSONRPC_INVALID_REQUEST
  else
    result := JSONRPC_PARSE_ERROR;
end;

function McpValidateRequestHeaders(const aHeaders, aBody: RawUtf8;
  aServer: TMcpServer; out aErrorMsg: RawUtf8): boolean;
var
  doc: TDocVariantData;
  params: PDocVariantData;
  method, name, bodyName: RawUtf8;
begin
  result := false;
  aErrorMsg := '';
  // the same complete parse as ParseRequest: headers are compared against the
  // body that will actually be executed, not against a valid prefix of it
  McpInitJsonComplete(doc, aBody, JSON_FAST);

  // MCP-Protocol-Version: REQUIRED, and must equal the _meta value. We only
  // check presence/equality here — whether we *speak* that version is decided
  // centrally in ValidateRequestMeta (-32022), not per entry point.
  name := McpHeaderValue(aHeaders, 'MCP-PROTOCOL-VERSION');
  if name = '' then
  begin
    aErrorMsg := 'Missing required header MCP-Protocol-Version';
    exit;
  end;
  // Compare against the body — but only for requests. The spec leaves header
  // requirements for notification POSTs undefined, and a notification carries
  // no _meta to compare against.
  // presence of the member, not its content: "id": "" is a request too
  if doc.GetValueIndex('id') >= 0 then
  begin
    bodyName := '';
    if doc.GetAsDocVariant('params', params) and params^.IsObject then
      if params^.GetAsDocVariant('_meta', params) and params^.IsObject then
        bodyName := params^.U[MCP_META_PROTOCOL_VERSION];
    // An absent body value is a mismatch too, not a free pass: leaving the
    // header unchecked is exactly the split-source-of-truth the -32020 rule
    // exists to prevent (a proxy routes on the header, we execute the body).
    if bodyName <> name then
    begin
      aErrorMsg := 'Header mismatch: MCP-Protocol-Version header value ''' +
        name + ''' does not match request body value ''' + bodyName + '''';
      exit;
    end;
  end;

  // Mcp-Method: REQUIRED on all requests, mirrors "method"
  method := McpHeaderValue(aHeaders, 'MCP-METHOD');
  if method = '' then
  begin
    aErrorMsg := 'Missing required header Mcp-Method';
    exit;
  end;
  if method <> doc.U['method'] then
  begin
    aErrorMsg := 'Header mismatch: Mcp-Method header value ''' + method +
      ''' does not match body value ''' + doc.U['method'] + '''';
    exit;
  end;

  // Mcp-Name: REQUIRED for the three name-carrying methods, mirroring
  // params.name (tools/call, prompts/get) or params.uri (resources/read)
  if (method = 'tools/call') or
     (method = 'resources/read') or
     (method = 'prompts/get') then
  begin
    bodyName := '';
    if doc.GetAsDocVariant('params', params) and params^.IsObject then
      if method = 'resources/read' then
        bodyName := params^.U['uri']
      else
        bodyName := params^.U['name'];
    // a value that is not header-safe travels as '=?base64?…?=' and MUST be
    // decoded before comparing, or every non-ASCII name would look mismatched
    name := McpDecodeHeaderValue(McpHeaderValue(aHeaders, 'MCP-NAME'));
    if name = '' then
    begin
      aErrorMsg := 'Missing required header Mcp-Name for ' + method;
      exit;
    end;
    if name <> bodyName then
    begin
      aErrorMsg := 'Header mismatch: Mcp-Name header value ''' + name +
        ''' does not match body value ''' + bodyName + '''';
      exit;
    end;
  end;

  // Validating the per-tool mirrors is what makes the mirroring trustworthy —
  // an intermediary routing on Mcp-Param-Region must not be able to disagree
  // with the region we actually execute against.
  if method = 'tools/call' then
    if not McpValidateParamHeaders(aHeaders, doc, aServer, aErrorMsg) then
      exit;

  result := true;
end;

function McpCollectHeaderParams(const aInputSchema: variant): TMcpHeaderParamDynArray;
var
  n, found: integer;

  // every x-mcp-header anywhere in the document, reachable or not
  function CountAnnotations(aNode: PDocVariantData): integer;
  var
    i: PtrInt;
    child: PDocVariantData;
  begin
    result := 0;
    if aNode = nil then
      exit;
    for i := 0 to aNode^.Count - 1 do
    begin
      if aNode^.IsObject and
         (aNode^.Names[i] = MCP_SCHEMA_HEADER_ANNOTATION) then
        inc(result);
      child := _Safe(aNode^.Values[i]);
      if child^.Count > 0 then
        inc(result, CountAnnotations(child));
    end;
  end;

  procedure Walk(aSchema: PDocVariantData; const aPath: TRawUtf8DynArray);
  var
    props, prop: PDocVariantData;
    i, k: PtrInt;
    headerName, propType: RawUtf8;
    path: TRawUtf8DynArray;
  begin
    if (aSchema = nil) or
       not aSchema^.GetAsDocVariant('properties', props) or
       not props^.IsObject then
      exit;
    for i := 0 to props^.Count - 1 do
    begin
      prop := _Safe(props^.Values[i]);
      if not prop^.IsObject then
        continue;
      path := copy(aPath);
      AddRawUtf8(path, props^.Names[i]);
      if prop^.GetAsRawUtf8(MCP_SCHEMA_HEADER_ANNOTATION, headerName) then
      begin
        if not McpIsHeaderToken(headerName) then
          raise EMcpException.CreateUtf8(
            'x-mcp-header "%" on "%" is not a valid HTTP field-name token',
            [headerName, RawUtf8ArrayToCsv(path, '.')]);
        // "MUST only be applied to parameters with primitive types (integer,
        // string, boolean). Parameters with type number are NOT permitted" —
        // a float has no round-trippable decimal form, so header and body
        // could not be compared reliably
        propType := prop^.U['type'];
        if (propType <> 'string') and
           (propType <> 'integer') and
           (propType <> 'boolean') then
          raise EMcpException.CreateUtf8(
            'x-mcp-header on "%" needs type string/integer/boolean, not "%"',
            [RawUtf8ArrayToCsv(path, '.'), propType]);
        for k := 0 to n - 1 do
          // case-INSENSITIVE uniqueness: HTTP field names are case-insensitive,
          // so 'Region' and 'region' would be one and the same header
          if IdemPropNameU(result[k].Name, headerName) then
            raise EMcpException.CreateUtf8(
              'duplicate x-mcp-header "%" in the same inputSchema', [headerName]);
        SetLength(result, n + 1);
        result[n].Path := path;
        result[n].Name := headerName;
        inc(n);
      end;
      // nested objects stay statically reachable as long as every step is a
      // `properties` key, so recursion follows exactly that one edge
      Walk(prop, path);
    end;
  end;

var
  schema: PDocVariantData;
begin
  result := nil;
  n := 0;
  schema := _Safe(aInputSchema);
  if not schema^.IsObject then
    exit;
  Walk(schema, nil);
  // An annotation that our walk did NOT reach sits under items/oneOf/$ref/…,
  // where the spec says it makes the tool definition invalid. Silently ignoring
  // it would ship a tool whose author believes a header is being mirrored.
  found := CountAnnotations(schema);
  if found <> n then
    raise EMcpException.CreateUtf8(
      'x-mcp-header must be statically reachable through `properties` only: ' +
      '% of % annotation(s) sit under items/composition/$ref', [found - n, found]);
end;

function McpMatchUriTemplate(const aTemplate, aUri: RawUtf8;
  out aVars: variant): boolean;
var
  vars: TDocVariantData;
  t, u, close, litStart, p: PtrInt;
  name, lit, value: RawUtf8;
begin
  result := false;
  SetVariantNull(aVars);
  if (aTemplate = '') or
     (aUri = '') then
    exit;
  vars.InitFast(dvObject);
  t := 1;
  u := 1;
  while t <= length(aTemplate) do
    if aTemplate[t] = '{' then
    begin
      close := PosEx('}', aTemplate, t);
      if close = 0 then
        exit; // malformed template: an unclosed expression matches nothing
      name := copy(aTemplate, t + 1, close - t - 1);
      // reject every RFC 6570 operator/modifier rather than mis-read it
      if (name = '') or
         (PosExChar(',', name) > 0) or
         (PosExChar('*', name) > 0) or
         (PosExChar(':', name) > 0) or
         not (name[1] in ['A'..'Z', 'a'..'z', '0'..'9', '_']) then
        exit;
      t := close + 1;
      // the literal run that follows delimits this variable's value
      litStart := t;
      while (t <= length(aTemplate)) and
            (aTemplate[t] <> '{') do
        inc(t);
      lit := copy(aTemplate, litStart, t - litStart);
      if lit = '' then
      begin
        // last expression in the template: it takes the rest of the URI
        value := copy(aUri, u, length(aUri) - u + 1);
        u := length(aUri) + 1;
      end
      else
      begin
        p := PosEx(lit, aUri, u);
        if p = 0 then
          exit;
        value := copy(aUri, u, p - u);
        u := p + length(lit);
      end;
      // an empty capture would let 'file:///{path}' answer for 'file:///'
      if value = '' then
        exit;
      vars.AddValue(name, RawUtf8ToVariant(UrlDecode(value)));
    end
    else
    begin
      // a literal run before the first expression: must match position for position
      litStart := t;
      while (t <= length(aTemplate)) and
            (aTemplate[t] <> '{') do
        inc(t);
      lit := copy(aTemplate, litStart, t - litStart);
      if copy(aUri, u, length(lit)) <> lit then
        exit;
      inc(u, length(lit));
    end;
  // the URI must be fully consumed: a trailing remainder is a different URI
  if u <> length(aUri) + 1 then
    exit;
  aVars := variant(vars);
  result := true;
end;

function McpClientSupportsExtension(const aClientCapabilities: variant;
  const aId: RawUtf8): boolean;
var
  ext: PDocVariantData;
begin
  // presence of the key is the declaration; the value is the extension's own
  // settings object, which only that extension knows how to read
  result := _Safe(aClientCapabilities)^.GetAsDocVariant('extensions', ext) and
            ext^.IsObject and
            (ext^.GetValueIndex(aId) >= 0);
end;


{ ************ TMcpSubscription }

constructor TMcpSubscription.Create(const aId: variant;
  const aFilter: TMcpNotificationFilter; const aPrincipal: RawUtf8);
begin
  inherited Create;
  fSafe.Init;
  fId := aId;
  fFilter := aFilter;
  fPrincipal := aPrincipal;
  fOpenedUnix := UnixTimeUtc;
end;

destructor TMcpSubscription.Destroy;
begin
  fPending := nil;
  fSafe.Done;
  inherited;
end;

function TMcpSubscription.GetCancelled: boolean;
begin
  fSafe.Lock;
  try
    result := fCancelled;
  finally
    fSafe.UnLock;
  end;
end;

procedure TMcpSubscription.Push(const aJson: RawUtf8);
begin
  if aJson = '' then
    exit;
  fSafe.Lock;
  try
    if fCancelled then
      exit; // do not grow a queue nobody will drain
    if fPendingCount >= MCP_SUBSCRIPTION_MAX_PENDING then
    begin
      // Backpressure: the reader is not keeping up (a stalled client, or a
      // burst of resource updates). Without a bound this queue would grow
      // until the process dies, and MaxSubscriptions only caps how MANY
      // queues exist, not how large one gets. Drop the stream instead.
      fCancelled := true;
      if fCancelReason = '' then
        fCancelReason := 'the client was not draining this subscription';
      fPending := nil;
      fPendingCount := 0;
      exit;
    end;
    if fPendingCount = length(fPending) then
      SetLength(fPending, NextGrow(fPendingCount));
    fPending[fPendingCount] := aJson;
    inc(fPendingCount);
  finally
    fSafe.UnLock;
  end;
end;

function TMcpSubscription.Drain(out aJson: TRawUtf8DynArray): boolean;
begin
  fSafe.Lock;
  try
    result := fPendingCount > 0;
    if not result then
      exit;
    SetLength(fPending, fPendingCount); // hand over exactly what is queued
    aJson := fPending;
    fPending := nil;
    fPendingCount := 0;
  finally
    fSafe.UnLock;
  end;
end;

function TMcpSubscription.WatchesResource(const aUri: RawUtf8): boolean;
begin
  // the filter is immutable after Create, so this needs no lock
  result := FindRawUtf8(fFilter.ResourceSubscriptions, aUri) >= 0;
end;

procedure TMcpSubscription.Cancel(const aReason: RawUtf8);
begin
  fSafe.Lock;
  try
    // keep the FIRST reason: it is the one that actually ended the stream, and
    // a later blanket Cancel (shutdown sweeping up everything) would otherwise
    // overwrite the specific cause with a generic one
    if not fCancelled then
      fCancelReason := aReason;
    fCancelled := true;
  finally
    fSafe.UnLock;
  end;
end;

function TMcpSubscription.CancelReason: RawUtf8;
begin
  fSafe.Lock;
  try
    result := fCancelReason;
  finally
    fSafe.UnLock;
  end;
end;


{ ************ Client-side Request Metadata Helper }

function McpRequestMeta(const aClientName, aClientVersion: RawUtf8): variant;
var
  doc: TDocVariantData;
begin
  doc.InitObject([
    MCP_META_PROTOCOL_VERSION, MCP_PROTOCOL_VERSION,
    // REQUIRED even when empty — see ValidateRequestMeta
    MCP_META_CLIENT_CAPABILITIES, _ObjFast([])], JSON_FAST);
  if aClientName <> '' then
    doc.AddValue(MCP_META_CLIENT_INFO,
      _ObjFast(['name', aClientName, 'version', aClientVersion]));
  result := variant(doc);
end;

function McpRequestParams(const aParams: variant;
  const aClientName, aClientVersion: RawUtf8): variant;
var
  doc, meta: TDocVariantData;
  src, srcMeta: PDocVariantData;
  required: variant;
  i: PtrInt;
begin
  doc.InitObject([], JSON_FAST);
  src := _Safe(aParams);
  if src^.IsObject then
    for i := 0 to src^.Count - 1 do
      if src^.Names[i] <> '_meta' then
        doc.AddValue(src^.Names[i], src^.Values[i]);

  // Merge into the caller's own _meta instead of appending a second one:
  // TDocVariantData stores duplicate names happily, but every lookup returns
  // the FIRST — so an appended _meta would be invisible to the server, which
  // would then reject the request for missing protocol fields. Caller keys
  // (e.g. a progressToken) survive; the protocol fields are authoritative.
  meta.InitObject([], JSON_FAST);
  if src^.GetAsDocVariant('_meta', srcMeta) and srcMeta^.IsObject then
    for i := 0 to srcMeta^.Count - 1 do
      meta.AddValue(srcMeta^.Names[i], srcMeta^.Values[i]);
  // keep the mandatory fields in a named local: _Safe() on a function result
  // would point into a temporary the compiler may release before the loop ends
  required := McpRequestMeta(aClientName, aClientVersion);
  srcMeta := _Safe(required);
  for i := 0 to srcMeta^.Count - 1 do
    meta.AddOrUpdateValue(srcMeta^.Names[i], srcMeta^.Values[i]);

  doc.AddValue('_meta', variant(meta));
  result := variant(doc);
end;


{ ************ TMcpResponseBuilder Implementation }

constructor TMcpResponseBuilder.Create;
begin
  inherited Create;
  fContent.InitArray([], JSON_FAST);
end;

function TMcpResponseBuilder.AddText(const aText: RawUtf8): TMcpResponseBuilder;
var
  textItem: TDocVariantData;
begin
  textItem.InitObject(['type', 'text', 'text', aText], JSON_FAST);
  fContent.AddItem(variant(textItem));
  result := self;
end;

function TMcpResponseBuilder.AddFile(const aFilePath, aFileName: RawUtf8): TMcpResponseBuilder;
var
  fileItem: variant;
  content: RawByteString;
  base64: RawUtf8;
  mimeType, fileName: RawUtf8;
begin
  if not FileExists(Utf8ToString(aFilePath)) then
    raise EMcpException.CreateUtf8('File not found: %', [aFilePath]);

  content := StringFromFile(Utf8ToString(aFilePath));
  base64 := BinToBase64(content);
  
  if aFileName = '' then
    fileName := ExtractNameU(aFilePath)
  else
    fileName := aFileName;
    
  mimeType := GetMimeContentType(content, Utf8ToString(aFilePath));

  // EmbeddedResource, as the schema defines it: the discriminator 'resource'
  // REQUIRES a nested resource object, and a binary one is BlobResourceContents
  // { uri; mimeType?; blob } - `data` belongs to Image/Audio, and `fileName`
  // exists in no ContentBlock variant at all. The flat shape this used to build
  // fit none of the five variants (schema.mdx: ContentBlock, EmbeddedResource,
  // BlobResourceContents), so a client validating the result rejected it.
  // The uri carries the BASE NAME only, never the path we read from: the
  // spec's own example is `file:///example.png`, and handing a caller the
  // server's directory layout is not part of returning a file.
  fileItem := _ObjFast([
    'type', 'resource',
    'resource', _ObjFast([
      'uri', 'file:///' + UrlEncodeName(fileName),
      'mimeType', mimeType,
      'blob', base64])
  ]);
  
  fContent.AddItem(fileItem);
  result := self;
end;

function TMcpResponseBuilder.SetError(aIsError: boolean): TMcpResponseBuilder;
begin
  fIsError := aIsError;
  result := self;
end;

function TMcpResponseBuilder.Build: variant;
var
  contentCopy: TDocVariantData;
  i: integer;
begin
  SetVariantNull(result);

  contentCopy.InitArray([], JSON_FAST);
  for i := 0 to fContent.Count - 1 do
    contentCopy.AddItem(fContent.Values[i]);

  _ObjAddProp('content', contentCopy, result);
  // only when set: a successful result carries no isError at all, as before
  if fIsError then
    _ObjAddProp('isError', true, result);
end;


end.
