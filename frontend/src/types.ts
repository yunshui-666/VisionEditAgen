export type Provider = 'mock' | 'wanx' | 'wanx27' | 'seedream'
export type Box = [number, number, number, number]

export interface Configuration {
  default_provider: Provider
  cloud_available: boolean
  seedream_available: boolean
  retry_limits: { default_per_task: number; max_per_task: number }
  models: { llm: string; vlm: string; image: string; wanx27: string; seedream: string }
  max_upload_mb: number
}

export interface Upload {
  image_id: string
  width: number
  height: number
  url: string
  instruction?: string
}

export interface VisualReview {
  status: string
  ssim: number | null
  mae: number | null
  changed_ratio: number | null
  reason: string
  protected_pixels: number
  ssim_pixels: number
}

export interface Evaluation {
  passed: boolean
  review_pending?: boolean
  error_type: string | null
  reason: string
  correction_suggestion: string
  semantic: { semantic_score: number; failed_task_ids: string[]; findings?: {
    task_id: string | null
    requirement: string
    verdict: 'passed' | 'failed' | 'uncertain' | 'deferred'
    observation: string
    repair?: { action: 'refine' | 'restore'; instruction: string } | null
  }[] } | null
  visual: VisualReview | null
}

export interface Version {
  version_id: string
  parent_version_id: string | null
  task_id: string | null
  image_url: string
  mask_url: string | null
  overlay_url: string | null
  frame: Box
  evaluation: Evaluation | null
  status: string
  tool_name: string
}

export interface SubTask {
  task_id: string
  target: string
  instruction: string
  generation_instruction?: string | null
  operation: string
  status: string
  retry_count: number
  constraints: string[]
  acceptance_criteria: string[]
  primary_goal?: string | null
  refinement_criteria?: string[]
  dependencies: string[]
}

export interface Correction {
  action?: string
  detail?: string
  error_type?: string
  rollback_version?: string
  reference_version?: string
  repair_source_version?: string
  bbox?: Box
  instruction?: string
  requirement?: string
  route?: string
  before?: { padding: number; technique: string; seed: number; bbox: Box | null; prompt: string }
  after?: { padding: number; technique: string; seed: number; prompt: string }
}

export interface Job {
  job_id: string
  status: string
  note: string
  provider: Provider
  user_instruction: string
  node: string | null
  current_task_id: string | null
  tasks: SubTask[]
  quality_issues?: Record<string, { requirement: string; observation: string }[]>
  total_api_calls: number
  model_calls: number
  estimated_cost: number
  max_retries: number
  retry_count: number
  bounding_box: Box | null
  grounding_candidates: { bbox: Box; label: string; confidence: number }[] | null
  grounding_reason: string | null
  selected_tool: string | null
  current_version: Version
  result_version: Version | null
  candidate_version?: Version
  live_overlay_url?: string
  final_evaluation: Evaluation | null
  evaluation_result: Evaluation | null
  correction_strategy: Correction | null
}

export interface JobEvent extends Correction {
  id: number
  at: string
  kind: string
  message: string
  node?: string
  task_id?: string
  tool?: string
  version_id?: string
  simulated?: boolean
}
