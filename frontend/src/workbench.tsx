import { useEffect, useRef, useState } from 'react'
import type { CSSProperties, PointerEvent } from 'react'
import {
  Activity, ArrowDownToLine, ArrowRight, Check, Circle, CircleAlert, Clapperboard, Clock3, Code2,
  Crosshair, FileImage, FlaskConical, History, ImagePlus, Layers3, LoaderCircle, Scan, Send,
  SlidersHorizontal, SplitSquareHorizontal, Square, Terminal, UploadCloud, WandSparkles,
} from 'lucide-react'

import { api, openSession, post } from './api'
import type { Box, Configuration, Evaluation, Job, JobEvent, Provider, Upload, Version } from './types'

const ACTIVE = new Set(['queued', 'running', 'awaiting_confirmation'])
const LABELS: Record<string, string> = {
  queued: '已排队', running: '执行中', awaiting_confirmation: '等待框选', succeeded: '已通过',
  partial: '部分完成', failed: '未通过', canceled: '已取消', skipped: '已跳过', pending: '待执行',
  original: '原图', accepted: '已验收', candidate: '待验收', rejected: '已拒绝', restored: '已恢复', rolled_back: '已回滚',
}
const NODES: Record<string, string> = {
  perception_node: '视觉感知', planner_node: '拆解任务', select_task_node: '选择子任务',
  grounding_node: '目标定位', mask_node: '构建 Mask', tool_selection_node: '选择工具',
  execute_node: '执行编辑', refine_node: '局部精修', evaluate_node: '候选验收', reflection_node: '反馈与修正',
  commit_version_node: '提交版本', final_review_node: '全局验收', output_node: '输出结果',
}
const EVENT_LABELS: Record<string, string> = {
  job: '任务', state: '节点', tool_call: '工具', tool_selection: '工具选择', planning: '规划',
  grounding: '定位', mask: 'Mask', version: '版本', final_review: '全局验收', output: '输出',
  reflection: '修正', evaluation: '评估', confirmation: '确认', task: '子任务',
}
const STORAGE_KEY = 'visionedit.last-job'

function statusLabel(value: string) {
  return LABELS[value] || value
}

function pill(status: string) {
  return <span className={`pill pill-${status}`}>{statusLabel(status)}</span>
}

const errorText = (error: unknown) => error instanceof Error ? error.message : '操作失败，请重试。'

function timeLabel(value: string) {
  return new Date(value).toLocaleTimeString('zh-CN', { hour12: false })
}

function timeNumber(value: number | null | undefined, digits: number) {
  return value == null ? '—' : value.toFixed(digits)
}

export function Workbench() {
  const [config, setConfig] = useState<Configuration>()
  const [upload, setUpload] = useState<Upload>()
  const [instruction, setInstruction] = useState('')
  const [provider, setProvider] = useState<Provider>('mock')
  const [retries, setRetries] = useState(4)
  const [jobId, setJobId] = useState(() => localStorage.getItem(STORAGE_KEY) || '')
  const [job, setJob] = useState<Job>()
  const [versions, setVersions] = useState<Version[]>([])
  const [events, setEvents] = useState<JobEvent[]>([])
  const [chosen, setChosen] = useState<string>()
  const [tab, setTab] = useState<'compare' | 'mask' | 'result'>(() => jobId ? 'result' : 'compare')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [connected, setConnected] = useState(false)
  const [streaming, setStreaming] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const hasActiveJob = job ? ACTIVE.has(job.status) : Boolean(jobId)
  const usesLocationHint = (job?.provider ?? provider) === 'wanx27'

  useEffect(() => {
    let alive = true
    openSession().then((value) => {
      if (!alive) return
      setConfig(value)
      setProvider(value.default_provider)
      setRetries(value.retry_limits.default_per_task)
      setConnected(true)
    }).catch((e: unknown) => { if (alive) setError(errorText(e)) })
    return () => { alive = false }
  }, [])

  useEffect(() => {
    if (!jobId || !connected) return
    let active = true
    let timer: number | undefined
    let refreshOrder = 0
    const base = `/api/jobs/${jobId}`
    const refresh = () => {
      const order = ++refreshOrder
      return Promise.all([api<Job>(base), api<Version[]>(base + '/versions')])
        .then(([nextJob, nextVersions]) => {
          if (!active || order !== refreshOrder) return
          setJob(nextJob)
          setVersions(nextVersions)
        })
        .catch((e: unknown) => { if (active) setError(errorText(e)) })
    }
    void api<{ job: Job; versions: Version[]; events: JobEvent[] }>(base + '/report').then((report) => {
      if (!active) return
      if (!refreshOrder) {
        setJob(report.job)
        setVersions(report.versions)
      }
      setEvents((items) => mergeEvents(items, report.events))
      if (!upload) {
        setInstruction(report.job.user_instruction)
        setProvider(report.job.provider)
        setRetries(report.job.max_retries)
      }
    }).catch((e: unknown) => {
      if (!active) return
      setError(errorText(e))
      localStorage.removeItem(STORAGE_KEY)
      setJobId('')
    })

    const stream = new EventSource(base + '/events')
    stream.onopen = () => { if (active) setStreaming(true) }
    stream.onmessage = (message) => {
      if (!active) return
      const event: JobEvent = JSON.parse(message.data)
      setEvents((items) => mergeEvents(items, [event]))
      if (timer === undefined) {
        timer = window.setTimeout(() => { timer = undefined; void refresh() }, 120)
      }
    }
    stream.addEventListener('end', () => {
      stream.close()
      if (active) {
        setStreaming(false)
        void refresh()
      }
    })
    stream.onerror = () => { if (active) setStreaming(false) }
    return () => {
      active = false
      window.clearTimeout(timer)
      stream.close()
      setStreaming(false)
    }
    // Changes to a draft must not reconnect the current job's event stream.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, connected])

  const baseline = versions.find((item) => item.version_id === 'V0')
  const beforeUrl = baseline?.image_url || upload?.url
  const beforeFrame: Box | undefined = baseline?.frame || (upload ? [0, 0, upload.width, upload.height] : undefined)
  const viewed = chosen ? versions.find((item) => item.version_id === chosen) : job?.result_version
  const overlay = chosen ? viewed?.overlay_url : job?.live_overlay_url || viewed?.overlay_url
  const evaluation = chosen ? viewed?.evaluation : job?.final_evaluation || job?.evaluation_result
  const toolCalls = events.filter((item) => item.kind === 'tool_call' || item.kind === 'tool_selection')
  const lastCorrection = [...events].reverse().find((item) => item.kind === 'reflection')
  const correction = job?.correction_strategy?.action ? job.correction_strategy : lastCorrection

  async function action(run: () => Promise<void>) {
    setError('')
    setBusy(true)
    try {
      await run()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  function setSource(value: Upload) {
    localStorage.removeItem(STORAGE_KEY)
    setJobId('')
    setJob(undefined)
    setVersions([])
    setEvents([])
    setChosen(undefined)
    setTab('compare')
    setUpload(value)
    if (value.instruction) setInstruction(value.instruction)
  }

  function addFile(file?: File) {
    if (!file || !config || hasActiveJob || busy) return
    if (file.size > config.max_upload_mb * 1024 ** 2) {
      setError(`图片超过 ${config.max_upload_mb} MB。`)
      return
    }
    const data = new FormData()
    data.set('file', file)
    void action(async () => setSource(await api<Upload>('/api/images/upload', { method: 'POST', body: data })))
  }

  function start() {
    const imageId = upload?.image_id || (baseline && beforeUrl ? localStorage.getItem('visionedit.last-image') : null)
    if (!imageId || hasActiveJob) return
    void action(async () => {
      const result = await post<{ job_id: string }>('/api/jobs', {
        image_id: imageId, instruction: instruction.trim(), provider, max_retries: retries,
      })
      setJob(undefined)
      setVersions([])
      setEvents([])
      setChosen(undefined)
      setTab('result')
      localStorage.setItem(STORAGE_KEY, result.job_id)
      localStorage.setItem('visionedit.last-image', imageId)
      setJobId(result.job_id)
    })
  }

  function restore() {
    if (!job || !viewed || !chosen) return
    void action(async () => {
      await post(`/api/jobs/${job.job_id}/rollback`, { version_id: viewed.version_id })
      const report = await api<{ job: Job; versions: Version[]; events: JobEvent[] }>(`/api/jobs/${job.job_id}/report`)
      setJob(report.job)
      setVersions(report.versions)
      setEvents(report.events)
      setChosen(undefined)
    })
  }

  const permitRestore = Boolean(job && chosen && viewed && !hasActiveJob &&
    ['original', 'accepted', 'restored', 'rolled_back'].includes(viewed.status) &&
    viewed.version_id !== job.current_version.version_id)

  return (
    <>
      <header className="topbar">
        <div className="brand"><span className="brand-icon"><Scan size={22} strokeWidth={2} /></span>
          <div><strong>VisionEdit</strong><span className="brand-agent">Agent</span></div>
        </div>
        <span className="top-divider" />
        <span className="top-label">图像编辑工作台</span>
        <div className="top-status">
          {provider === 'mock' && <span className="mock-badge"><FlaskConical size={13} /> Mock 模式</span>}
          <span className={`service-status ${connected ? 'is-connected' : ''}`}><i />{connected ? '本地服务已连接' : '正在连接服务'}</span>
        </div>
      </header>

      <main>
        <div className="heading">
          <div>
            <h1>图像编辑工作台</h1>
            <p>用自然语言编辑图片，查看每一步修改和验收。</p>
          </div>
          <button className="button subtle demo-action" disabled={!connected || busy || hasActiveJob}
            onClick={() => void action(async () => setSource(await post<Upload>('/api/images/demo')))}>
            <ImagePlus size={16} /> 载入示例
          </button>
        </div>
        {error && <div className="alert" role="alert"><CircleAlert size={17} />{error}
          <button className="icon-button" aria-label="关闭提示" onClick={() => setError('')}>×</button></div>}
        <div className="layout">
          <section className="panel settings-panel" aria-labelledby="settings-heading">
            <div className="panel-heading"><SlidersHorizontal size={17} /><h2 id="settings-heading">编辑设置</h2></div>
            <div className="panel-content">
              <label className="field-label" htmlFor="source-image">源图片</label>
              <input id="source-image" className="visually-hidden" type="file" ref={fileInput} accept="image/png,image/jpeg,image/webp"
                onChange={(event) => { addFile(event.target.files?.[0]); event.target.value = '' }} />
              <button className={`dropzone ${beforeUrl ? 'has-image' : ''}`} type="button"
                disabled={!connected || busy || hasActiveJob} onClick={() => fileInput.current?.click()}
                onDragOver={(event) => event.preventDefault()}
                onDrop={(event) => { event.preventDefault(); addFile(event.dataTransfer.files[0]) }}>
                {beforeUrl ? <img src={beforeUrl} alt="" /> : <span className="drop-icon"><UploadCloud size={23} /></span>}
                <span><strong>{beforeUrl ? '替换源图片' : '点击或拖拽上传'}</strong>
                <small>{beforeFrame ? `${beforeFrame[2]} × ${beforeFrame[3]} px`
                  : `PNG、JPG、WebP · ${config?.max_upload_mb ?? 12} MB 以内`}</small></span>
              </button>

              <label className="field-label" htmlFor="edit-instruction">编辑指令</label>
              <textarea id="edit-instruction" rows={6} maxLength={4000} value={instruction}
                placeholder="例如：将沙发改成深蓝色，删除桌上的杯子，保持其他区域不变。"
                onChange={(event) => setInstruction(event.target.value)} disabled={hasActiveJob} />
              <div className="character-count">{instruction.length} / 4000</div>

              <label className="field-label" htmlFor="provider">模型模式</label>
              <select id="provider" value={provider} disabled={hasActiveJob || !config}
                onChange={(event) => setProvider(event.target.value as Provider)}>
                <option value="mock">Mock · CPU 模拟</option>
                <option value="wanx" disabled={!config?.cloud_available}>云端 · 通义万相</option>
                <option value="wanx27" disabled={!config?.cloud_available}>云端 · 万相 2.7 Pro</option>
                <option value="seedream" disabled={!config?.seedream_available}>云端 · Seedream（全图）</option>
              </select>
              <p className="field-note">{provider === 'mock' ? '支持示例场景和确定性图像操作。'
                : `${config?.models.llm} / ${config?.models.vlm} / ${config?.models[provider === 'wanx' ? 'image' : provider]}`}</p>
              {provider === 'seedream' && <p className="field-note">Seedream 以全图指令编辑，Mask 用于评估和本地复合。</p>}
              {provider === 'wanx27' && <p className="field-note">定位框标记作用点，阴影和反光可随画面自然延展。</p>}

              <div className="retry-row"><label className="field-label" htmlFor="retries">每项最大重试</label>
                <select id="retries" value={retries} disabled={hasActiveJob}
                  onChange={(event) => setRetries(Number(event.target.value))}>
                  {Array.from({length: (config?.retry_limits.max_per_task ?? retries) + 1}, (_, count) =>
                    <option key={count} value={count}>{count} 次</option>)}
                </select>
              </div>
              {hasActiveJob ? <button className="button cancel primary-width" disabled={busy || !jobId}
                onClick={() => void action(async () => { await post(`/api/jobs/${jobId}/cancel`) })}>
                <Square size={15} /> 取消任务
              </button> : <button className="button primary primary-width" disabled={busy || !beforeUrl || instruction.trim().length < 2}
                onClick={start}>{busy ? <LoaderCircle className="spin" size={17} /> : <WandSparkles size={17} />}
                开始编辑 <ArrowRight size={17} className="button-arrow" />
              </button>}
            </div>
          </section>

          <section className="panel preview-panel" aria-labelledby="preview-heading">
            <div className="panel-heading preview-heading"><Layers3 size={17} /><h2 id="preview-heading">图像预览</h2>
              {viewed && <a className="icon-button download" href={viewed.image_url} download={`visionedit-${viewed.version_id}.png`}
                title="下载此版本" aria-label="下载此版本"><ArrowDownToLine size={17} /></a>}
            </div>
            <div className="tabs" aria-label="预览模式">
              <button onClick={() => setTab('compare')} aria-pressed={tab === 'compare'}><SplitSquareHorizontal size={15} /> 前后对比</button>
              <button onClick={() => setTab('result')} aria-pressed={tab === 'result'}><FileImage size={15} /> {chosen ? '历史版本' : '已验收结果'}</button>
              <button onClick={() => setTab('mask')} aria-pressed={tab === 'mask'}><Crosshair size={15} /> {usesLocationHint ? '定位框预览' : 'Mask 预览'}</button>
            </div>
            {job?.status === 'awaiting_confirmation' ?
              <ManualSelection job={job} busy={busy} onSubmit={(box) => void action(async () => {
                await post(`/api/jobs/${job.job_id}/grounding`, { task_id: job.current_task_id, bbox: box })
              })} />
              : <Preview before={beforeUrl} edited={viewed?.image_url} beforeFrame={beforeFrame}
                afterFrame={viewed?.frame} overlay={overlay} tab={tab} usesLocationHint={usesLocationHint}
                historyLabel={chosen && viewed ? statusLabel(viewed.status) : undefined}
                finished={Boolean(job && !hasActiveJob)} />}
            <div className="version-panel">
              <div className="version-title"><History size={16} /><h3>版本历史</h3>
                {versions.length > 0 && <span>{versions.length} 个版本</span>}
                {permitRestore && <button className="button subtle compact" disabled={busy} onClick={restore}>恢复选中版本</button>}
              </div>
              {versions.length ? <div className="version-list">
                <button className={`version-chip ${!chosen ? 'selected-version' : ''}`} onClick={() => { setChosen(undefined); setTab('result') }}>
                  <Layers3 size={16} /><span>最近已验收</span>
                </button>
                {versions.map((version) => <button key={version.version_id}
                  className={`version-chip ${chosen === version.version_id ? 'selected-version' : ''}`}
                  onClick={() => { setChosen(version.version_id); setTab('result') }} title={version.version_id}>
                  <img src={version.image_url} alt="" loading="lazy" /><span>{version.task_id || 'V0'} · {statusLabel(version.status)}</span>
                </button>)}
              </div> : <p className="muted">任务开始后可查看原图、候选和已验收版本。</p>}
            </div>
          </section>

          <aside className="panel agent-panel" aria-labelledby="agent-heading">
            <div className="panel-heading"><Activity size={17} /><h2 id="agent-heading">Agent 执行</h2>
              {job && pill(job.status)}
            </div>
            <div className="panel-content right-content">
              <div className="current-node">
                <small>当前节点</small>
                <strong>{job?.node ? NODES[job.node] || job.node : '等待任务'}</strong>
                {job?.note && <p>{job.note}</p>}
                {job?.selected_tool && <code>{job.selected_tool}</code>}
              </div>
              <div className="counters">
                <div><small>真实 API</small><strong>{job?.total_api_calls ?? 0}<span> 次</span></strong></div>
                <div><small>预计费用</small><strong>¥{(job?.estimated_cost ?? 0).toFixed(2)}</strong></div>
              </div>
              {job?.provider === 'mock' && <p className="field-note">Mock 调用 {job.model_calls} 次</p>}

              <div className="subheading"><Clapperboard size={15} /><h3>子任务</h3><span>{job?.tasks?.length ?? 0}</span></div>
              {job?.tasks?.length ? <ul className="task-list">
                {job.tasks.map((task) => <li key={task.task_id} className={task.task_id === job.current_task_id ? 'current-task' : ''}>
                  <details>
                    <summary><span className="task-name">{task.target}</span>{pill(task.status)}</summary>
                    <p>{task.instruction}</p>
                    {task.generation_instruction && <p>生成提示词 · {task.generation_instruction}</p>}
                    {task.primary_goal ? <p>主要效果 · {task.primary_goal}</p> :
                      <ul>{task.acceptance_criteria.map((item, index) => <li key={index}>{item}</li>)}</ul>}
                    {!!task.refinement_criteria?.length && <p>细节目标 · {task.refinement_criteria.join('、')}</p>}
                    {!!job.quality_issues?.[task.task_id]?.length && <>
                      <p>待精修问题</p>
                      <ul>{job.quality_issues[task.task_id].map((issue, index) =>
                        <li key={index}>{issue.observation}</li>)}</ul>
                    </>}
                    {task.dependencies.length > 0 && <p>依赖 {task.dependencies.join('、')}</p>}
                    <p>重试 {task.retry_count} 次</p>
                  </details>
                </li>)}
              </ul> : <p className="muted">规划完成后显示任务和验收标准。</p>}

              <div className="subheading"><Check size={15} /><h3>质量评估</h3></div>
              <Review evaluation={evaluation} />

              <div className="subheading"><WandSparkles size={15} /><h3>反馈与修正</h3></div>
              {correction ? <div className="correction">
                <strong>{correction.action}</strong>
                {correction.error_type && <code>{correction.error_type}</code>}
                {correction.detail && <p>{correction.detail}</p>}
                {correction.requirement && <p>验收项 · {correction.requirement}</p>}
                {correction.instruction && <p>修正指令 · {correction.instruction}</p>}
                {correction.bbox && <p>精修区域 · {correction.bbox.join('，')}</p>}
                {correction.repair_source_version && <p>精修来源 · {correction.repair_source_version}</p>}
                {correction.reference_version && <p>参考版本 · {correction.reference_version}</p>}
                {correction.before && correction.after && correction.before.padding !== correction.after.padding &&
                  <p>Mask 边距 {correction.before.padding} → {correction.after.padding} px</p>}
                {correction.rollback_version && <p>参考版本 {correction.rollback_version}</p>}
                {correction.after?.prompt && <details><summary>本轮提示词</summary><p>{correction.after.prompt}</p></details>}
              </div> : <p className="muted">候选未通过时显示修正依据。</p>}

              <div className="subheading"><Code2 size={15} /><h3>工具记录</h3><span>{toolCalls.length}</span></div>
              {toolCalls.length ? <ul className="tool-list">{toolCalls.slice(-8).reverse().map((item) =>
                <li key={item.id}><span>{item.tool || item.message}</span><time>{timeLabel(item.at)}</time></li>)}</ul>
                : <p className="muted">等待工具调用。</p>}
            </div>
          </aside>
        </div>

        <section className="panel log-panel" aria-label="执行日志">
          <div className="panel-heading"><Terminal size={17} /><h2>执行日志</h2>
            <span className={`log-live ${streaming ? 'live' : ''}`}><i />{streaming ? 'SSE 实时连接' : 'SSE'}</span>
            {!!jobId && <a className="report-link" href={`/api/jobs/${jobId}/report`}
              download={`visionedit-${jobId}-report.json`}>下载报告 <ArrowDownToLine size={14} /></a>}
          </div>
          <div className="logs">{events.length ? [...events].reverse().map((event) =>
            <div className="log-row" key={event.id}><time>{timeLabel(event.at)}</time>
              <span className={`log-kind kind-${event.kind}`}>{EVENT_LABELS[event.kind] || event.kind}</span>
              <span>{event.kind === 'state' && event.node ? NODES[event.node] || event.node : event.message}</span>
              {event.task_id && <code>{event.task_id}</code>}</div>)
            : <p className="muted"><Clock3 size={14} /> 任务开始后显示服务端执行记录。</p>}</div>
        </section>
      </main>
    </>
  )
}

function mergeEvents(existing: JobEvent[], received: JobEvent[]) {
  return Array.from(new Map([...existing, ...received].map((event) => [event.id, event])).values())
    .sort((a, b) => a.id - b.id)
}

function Review({ evaluation }: { evaluation?: Evaluation | null }) {
  if (!evaluation) return <p className="muted">有候选结果后显示验收结论。</p>
  return <div className={evaluation.passed ? 'review' : 'review review-failed'}>
    <div className="review-title">{evaluation.passed ? <Check size={16} /> : <CircleAlert size={16} />}
      <strong>{evaluation.review_pending ? '等待复查' : evaluation.passed ? '通过验收' : '未通过验收'}</strong></div>
    <p>{evaluation.reason}</p>
    {evaluation.error_type && <code>{evaluation.error_type}</code>}
    {evaluation.semantic && <div className="detail-line"><span>语义评分</span><strong>{timeNumber(evaluation.semantic.semantic_score, 2)}</strong></div>}
    {!!evaluation.semantic?.findings?.length && <details className="review-findings" open={!evaluation.passed}>
      <summary>逐项验收 · {evaluation.semantic.findings.length} 项</summary>
      <ul>{evaluation.semantic.findings.map((finding, index) => <li key={index}>
        <strong className={`finding-${finding.verdict}`}>
          {{passed: '通过', failed: '未通过', uncertain: '待确认', deferred: '待精修'}[finding.verdict]}
        </strong>
        <span>{finding.requirement}</span>
        <p>{finding.observation}</p>
      </li>)}</ul>
    </details>}
    {evaluation.visual && <div className="metrics">
      <div><span>SSIM</span><strong>{timeNumber(evaluation.visual.ssim, 3)}</strong></div>
      <div><span>MAE</span><strong>{timeNumber(evaluation.visual.mae, 2)}</strong></div>
      <div><span>像素变化</span><strong>{evaluation.visual.changed_ratio == null ? '—' : `${(evaluation.visual.changed_ratio*100).toFixed(1)}%`}</strong></div>
    </div>}
    {evaluation.visual?.reason && <p className="field-note">{evaluation.visual.reason}</p>}
  </div>
}

function Preview({ before, edited, overlay, beforeFrame, afterFrame, tab, usesLocationHint, historyLabel, finished }:
  { before?: string; edited?: string; overlay?: string | null; beforeFrame?: Box; afterFrame?: Box;
    tab: 'compare' | 'mask' | 'result'; usesLocationHint: boolean; historyLabel?: string; finished: boolean }) {
  const [position, setPosition] = useState(50)
  const matching = beforeFrame?.join(',') === afterFrame?.join(',')
  const canCompare = Boolean(edited && edited !== before && before && matching && !edited.includes('/V0/'))
  if (tab === 'mask') {
    const label = usesLocationHint ? '定位框' : '矩形 Mask'
    return <div className="canvas">
      {overlay ? <><img className="preview-image" src={overlay} alt={label} />
        <div className="canvas-label"><i /> {label}</div></>
        : <Empty title={`暂无${label}`} detail="目标定位后可查看编辑区域。" />}
    </div>
  }
  if (tab === 'result') {
    return <div className="canvas">{edited
      ? <><img className="preview-image" src={edited} alt={historyLabel || '最近已验收结果'} />
        {historyLabel && <div className="canvas-label">历史版本 · {historyLabel}</div>}</>
      : <Empty title={finished ? '暂无已验收结果' : '等待首次验收'}
        detail={finished ? '可在版本历史中查看候选和验收记录。' : '子任务通过后会在这里显示已保存的版本。'} />}</div>
  }
  if (!before) return <div className="canvas"><Empty title="添加图片开始编辑" detail="上传图片，或载入内置客厅示例。" /></div>
  if (edited && !matching) return <div className="canvas separate">
    <figure><img src={before} alt="编辑前图片" /><figcaption>编辑前</figcaption></figure>
    <figure><img src={edited} alt="编辑后图片" /><figcaption>编辑后 · 裁剪画幅</figcaption></figure>
  </div>
  return <div className="canvas">
    <div className="image-frame" style={{ '--position': `${position}%` } as CSSProperties}>
      <img className="preview-image" src={canCompare ? edited : before} alt={canCompare ? '编辑后图片' : '源图片'} />
      {canCompare && <>
        <img className="before-layer" src={before} alt="编辑前图片" />
        <div className="split-line"><span>‹ ›</span></div>
        <input type="range" min={0} max={100} value={position} aria-label="编辑前后对比滑块"
          onChange={(event) => setPosition(Number(event.target.value))} className="compare-slider" />
      </>}
    </div>
    <span className="canvas-label">{canCompare ? '编辑前' : '源图片'}</span>
    {canCompare && <span className="canvas-label after-label">编辑后</span>}
  </div>
}

function Empty({ title, detail }: { title: string; detail: string }) {
  return <div className="empty"><span className="empty-icon"><FileImage size={36} strokeWidth={1.25} /></span>
    <strong>{title}</strong><p>{detail}</p>
  </div>
}

function ManualSelection({ job, busy, onSubmit }: { job: Job; busy: boolean; onSubmit: (box: Box) => void }) {
  const [selection, setSelection] = useState<Box>()
  const start = useRef<[number, number] | null>(null)
  const [originX, originY, right, bottom] = job.current_version.frame
  const width = right-originX, height = bottom-originY

  function point(event: PointerEvent<HTMLDivElement>): [number, number] {
    const rect = event.currentTarget.getBoundingClientRect()
    const x = Math.round(Math.max(0, Math.min(1, (event.clientX-rect.left)/rect.width)) * width) + originX
    const y = Math.round(Math.max(0, Math.min(1, (event.clientY-rect.top)/rect.height)) * height) + originY
    return [x, y]
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    if (!start.current) return
    const [a,b] = start.current
    const [x,y] = point(event)
    setSelection([Math.min(a,x), Math.min(b,y), Math.max(a,x), Math.max(b,y)])
  }

  return <div className="manual">
    <div className="manual-message"><Crosshair size={18} /><div><strong>{job.provider === 'wanx27' ? '请框选编辑作用点' : '请确认编辑区域'}</strong>
      <p>{job.grounding_reason || '在图片上拖动框选目标。'}</p></div>
    </div>
    <div className="canvas manual-canvas"><div className="image-frame manual-image"
      onPointerDown={(event) => { start.current = point(event); event.currentTarget.setPointerCapture(event.pointerId); move(event) }}
      onPointerMove={move} onPointerUp={() => { start.current = null }} onPointerCancel={() => { start.current = null }}>
      <img src={job.current_version.image_url} className="preview-image" alt="在图中框选要编辑的区域" draggable={false} />
      {selection && <span className="manual-box" style={{ left: `${(selection[0]-originX)/width*100}%`,
        top: `${(selection[1]-originY)/height*100}%`, width: `${(selection[2]-selection[0])/width*100}%`,
        height: `${(selection[3]-selection[1])/height*100}%` }} />}
    </div></div>
    <div className="region-actions">
      {job.grounding_candidates?.map((item, index) => <button key={index} className="button subtle compact"
        onClick={() => setSelection(item.bbox)}><Circle size={12} /> {item.label} · {Math.round(item.confidence*100)}%</button>)}
      <div className="region-inputs">
        {['左', '上', '右', '下'].map((label, index) => <label key={label}>{label}
          <input type="number" value={selection?.[index] ?? ''} onChange={(event) => {
            const next = [...(selection || [originX, originY, right, bottom])] as Box
            next[index] = Number(event.target.value)
            setSelection(next)
          }} />
        </label>)}
      </div>
      <button className="button primary compact" disabled={busy || !selection || selection[2]-selection[0] < 2 || selection[3]-selection[1] < 2}
        onClick={() => selection && onSubmit(selection)}><Send size={14} /> 确认并继续</button>
    </div>
  </div>
}
