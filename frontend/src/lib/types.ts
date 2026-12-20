export type InterruptType =
  | "clarification_needed"
  | "toolcall_userconfirm"
  | "toolresult_userreview"
  | "human_review";

export interface InterruptPayload {
  type: InterruptType;
  question?: string;
  source_name?: string;
  dialect?: string;
  sql?: string;
  explanation?: string;
  structured_summary?: string;
  structured_sql?: string;
  analytics_summary?: string;
  rag_summary?: string;
  draft_answer?: string;
  score?: number;
  critique?: string;
  reason?: string;
}

export interface StructuredResult {
  source_name: string;
  sql: string;
  explanation: string;
  columns: string[];
  rows: Record<string, unknown>[];
  row_count: number;
  summary: string;
  attempts: number;
}

export interface RagCitation {
  source_name: string;
  doc_type: string;
  ticker?: string | null;
  fund_id?: string | null;
  date?: string | null;
  section_title: string;
  page_number?: number | null;
  score: number;
  excerpt: string;
  citation_tag: string;
}

export interface RagResult {
  search_query: string;
  applied_filters: Record<string, string>;
  passages_count: number;
  citations: RagCitation[];
  summary: string;
}

export interface AnalyticsResult {
  tools_used: string[];
  metrics: Record<string, unknown>;
  chart_specs: Record<string, unknown>[];
  python_code?: string | null;
  summary: string;
}

export interface ArtifactItem {
  type: string;
  spec: Record<string, unknown>;
}

export interface ReflectionInfo {
  faithfulness_score?: number;
  numerical_accuracy_score?: number;
  completeness_score?: number;
  overall_score?: number;
  passed?: boolean;
  critique?: string;
  needs_human_escalation?: boolean;
  skipped?: boolean;
}

export interface NodeTraceStep {
  node: string;
  elapsed_ms: number;
  route?: string;
  target_tickers?: string[];
  needs_structured?: boolean;
  needs_rag?: boolean;
  needs_analytics?: boolean;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  structured?: StructuredResult | null;
  rag?: RagResult | null;
  analytics?: AnalyticsResult | null;
  artifacts?: ArtifactItem[];
  reflection?: ReflectionInfo | null;
  route?: string | null;
  totalMs?: number;
}

export interface SourceInfo {
  name: string;
  type: string;
  dialect: string;
  description: string;
  tables: {
    name: string;
    row_count: number;
    columns: { name: string; data_type: string }[];
  }[];
}

export interface APIEndpointInfo {
  api_name: string;
  tool_name: string;
  method: string;
  path: string;
  summary: string;
  parameters: string[];
}

export interface ModelDiscovery {
  reachable: boolean;
  source_url: string;
  source_kind: "ollama" | "openai_compatible" | "unknown";
  models: string[];
  error?: string | null;
}

export interface ModelsResponse {
  active_preset: string;
  presets: Record<string, string>;
  agents: Record<
    string,
    {
      provider: string;
      model: string;
      temperature: number;
      num_ctx: number;
      reasoning?: boolean | null;
    }
  >;
  overrides: Record<string, string>;
  ollama_models: string[];
  ollama_base_url?: string;
  ollama_reachable?: boolean;
  catalog_models?: string[];
  discovery?: ModelDiscovery;
}

export interface MemoryContext {
  user_id: string;
  preferences: Record<string, unknown>;
  feedback_notes: string[];
  historic_qa: {
    query: string;
    summary: string;
    tickers: string[];
  }[];
}

export interface AnalystUsersResponse {
  users: string[];
}
