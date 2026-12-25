import { useEffect, useRef, useState, useCallback } from 'react'
import ReactMarkdown from 'react-markdown'
import { get, headers, streamChat } from './api.js'

const SUGGESTIONS = [
  'I know Python and pandas. What do I need to become an ML engineer?',
  'What do data scientists earn in the survey, and how many answered?',
  'Build me a 10 week plan: I know Python and SQL and want to be an AI app developer, 6 hours a week.',
  'Quiz me with a medium interview question about regularization.',
]
const TOOL_LABEL = {
  search_knowledge: 'Searching knowledge base', describe_data: 'Reading data schema', query_market_data: 'Querying survey data',
  skill_gap: 'Comparing skills with the role', build_roadmap: 'Building your roadmap', get_interview_question: 'Picking an interview question',
  get_reference_answer: 'Loading reference answer', load_skill: 'Loading skill', save_roadmap: 'Saving roadmap', log_application: 'Logging application',
  schedule_mock_interview: 'Booking mock interview', list_progress: 'Checking your tracker',
}
const TYPE_LABEL = { role: 'Role profile', market: 'Survey snapshot', lesson: 'Lesson', interview: 'Interview' }
const HANDLE_RE = /^[a-z0-9][a-z0-9_-]{2,23}$/

function withCitations(text, onCite) {
  return text.split(/(\[\d+\])/g).map((p, i) => {
    const m = p.match(/^\[(\d+)\]$/)
    return m ? <button key={i} className="cite" onClick={() => onCite(Number(m[1]))}>{m[1]}</button> : p
  })
}

function Message({ m, onCite, onFeedback }) {
  const [fb, setFb] = useState(m.feedback || null)
  const [open, setOpen] = useState(false)
  const [comment, setComment] = useState('')
  const send = (positive) => { setFb(positive ? 'up' : 'down'); onFeedback(m, positive, comment); setOpen(false) }
  const renderText = (children) => (typeof children === 'string' ? withCitations(children, (n) => onCite(m, n)) : children)
  const wrap = (children) => [].concat(children).map((c, i) => <span key={i}>{renderText(c)}</span>)
  return (
    <div className={`msg ${m.role}`}>
      <div className="avatar">{m.role === 'user' ? 'You' : '✦'}</div>
      <div className="bubble">
        {m.tools?.length > 0 && (
          <div className="tools">
            {m.tools.map((t, i) => (
              <span key={i} className={`chip ${t.done === false ? 'running' : ''}`} title={JSON.stringify(t.args)}>
                {t.done === false ? <i className="spin" /> : '✓'} {TOOL_LABEL[t.name] || t.name}
                {t.args?.query ? <em> “{t.args.query}”</em> : null}
                {t.args?.role ? <em> {t.args.role}</em> : null}
              </span>
            ))}
          </div>
        )}
        {m.content ? (
          <div className="md">
            <ReactMarkdown components={{ p: ({ children }) => <p>{wrap(children)}</p>, li: ({ children }) => <li>{wrap(children)}</li>,
              td: ({ children }) => <td>{wrap(children)}</td> }}>{m.content}</ReactMarkdown>
          </div>
        ) : m.streaming ? <div className="typing"><i /><i /><i /></div> : null}
        {m.error && <div className="error">{m.error}</div>}
        {m.role === 'assistant' && m.citations?.length > 0 && (
          <div className="sources">
            {m.citations.map((c) => (
              <button key={c.n} className="source" onClick={() => onCite(m, c.n)}>
                <b>{c.n}</b> {c.title.length > 38 ? c.title.slice(0, 36) + '…' : c.title}
              </button>
            ))}
          </div>
        )}
        {m.role === 'assistant' && m.trace_id && !m.streaming && (
          <div className="actions">
            <button className={fb === 'up' ? 'on' : ''} onClick={() => send(true)} aria-label="Helpful">👍</button>
            <button className={fb === 'down' ? 'on' : ''} onClick={() => (fb ? null : setOpen(!open))} aria-label="Not helpful">👎</button>
            <a href={`${m.mlflow_url}/#/experiments/${m.experiment_id}/traces?selectedEvaluationId=${m.trace_id}`} target="_blank" rel="noreferrer">View trace ↗</a>
            {open && (
              <div className="fbbox">
                <input placeholder="What was wrong? (optional)" value={comment} onChange={(e) => setComment(e.target.value)} />
                <button onClick={() => send(false)}>Send</button>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

function SignIn({ onSignIn }) {
  const [h, setH] = useState('')
  const ok = HANDLE_RE.test(h.trim().toLowerCase())
  return (
    <div className="signin">
      <form className="card" onSubmit={(e) => { e.preventDefault(); if (ok) onSignIn(h.trim().toLowerCase()) }}>
        <div className="brand big"><span className="logo">✦</span> Career Pilot</div>
        <h1>Plan your path into AI and data</h1>
        <p>Tell me what you know and where you want to go. I'll compare it with real role data, build a study plan from open courses, and help you practise interviews.</p>
        <label>Choose a handle</label>
        <input autoFocus value={h} placeholder="e.g. maya-dev" onChange={(e) => setH(e.target.value)} />
        <small>3 to 24 letters, digits, “-” or “_”. No password, no profile form: whatever you tell me in chat is remembered only under this handle, and you can erase it at any time.</small>
        <button disabled={!ok}>Start</button>
      </form>
      <div className="foot">Open data: O*NET 31.1 (CC BY 4.0) · Stack Overflow Developer Survey 2026 (ODbL) · Microsoft and Hugging Face open courses</div>
    </div>
  )
}

function GapPanel({ user, roles, role, setRole, facts }) {
  const [skills, setSkills] = useState('')
  const [res, setRes] = useState(null)
  const [err, setErr] = useState('')
  useEffect(() => { if (!skills && facts.length) setSkills(facts.filter((f) => /know|skill|use|experience/i.test(f)).map((f) => f.replace(/^the user\s*/i, '').replace(/^(knows|has|uses)\s*/i, '')).join(', ')) }, [facts])
  const run = async () => {
    setErr(''); setRes(null)
    try { setRes(await get(`/api/skill-gap?role=${encodeURIComponent(role)}&skills=${encodeURIComponent(skills)}`, user)) } catch { setErr('Could not compute the gap.') }
  }
  return (
    <div className="gap">
      <label>Target role</label>
      <select value={role} onChange={(e) => setRole(e.target.value)}>{roles.map((r) => <option key={r.role_id} value={r.role_id}>{r.name}</option>)}</select>
      <label>Skills you have (comma separated)</label>
      <textarea rows={2} value={skills} placeholder="python, pandas, sql" onChange={(e) => setSkills(e.target.value)} />
      <button className="go" onClick={run}>Compare</button>
      {err && <div className="error">{err}</div>}
      {res && (
        <>
          <div className="meter"><div className="bar"><i style={{ width: `${res.match_percent}%` }} /></div><b>{res.match_percent}%</b><span>of the weighted skills for {res.role}</span></div>
          {res.covered.map((c) => <div key={c.competency} className="row ok"><span className="dot" />{c.name}<em>{c.priority}</em></div>)}
          {res.missing.map((c) => (
            <div key={c.competency} className="row miss"><span className="dot" />{c.name}<em>{c.priority}</em>
              <small>{c.open_lessons_available ? `${c.open_lessons_available} open lessons` : 'no open lesson in our data'}
                {c.survey_evidence ? ` · ${c.survey_evidence.share_percent}% of respondents use ${c.survey_evidence.tool} (n=${c.survey_evidence.respondents_n})` : ''}</small></div>
          ))}
          <p className="note">{res.note}</p>
        </>
      )}
    </div>
  )
}

function TrackerPanel({ user, tick }) {
  const [p, setP] = useState(null)
  useEffect(() => { get('/api/progress', user).then(setP).catch(() => setP(null)) }, [user, tick])
  if (!p) return <div className="empty">Nothing saved yet. Ask me to “save this roadmap” or “log my application”.</div>
  const none = !p.roadmaps.length && !p.applications.length && !p.mock_interviews.length
  return (
    <div className="tracker">
      {none && <div className="empty">Nothing saved yet. Ask me to “save this roadmap” or “log my application”.</div>}
      {p.roadmaps.length > 0 && <><h4>Roadmaps</h4>{p.roadmaps.map((r) => <div key={r.id} className="item"><b>{r.role}</b><span>{r.summary}</span></div>)}</>}
      {p.applications.length > 0 && <><h4>Applications</h4>{p.applications.map((a) => <div key={a.id} className="item"><b>{a.job_title}</b><span>{a.company}</span><em className={`st ${a.status}`}>{a.status}</em></div>)}</>}
      {p.mock_interviews.length > 0 && <><h4>Mock interviews</h4>{p.mock_interviews.map((m) => <div key={m.id} className="item"><b>{m.topic}</b><span>{m.when}</span></div>)}</>}
    </div>
  )
}

export default function App() {
  const [user, setUser] = useState(localStorage.getItem('handle') || '')
  const [roles, setRoles] = useState([])
  const [role, setRole] = useState(localStorage.getItem('role') || 'ml-engineer')
  const [sessions, setSessions] = useState([])
  const [sid, setSid] = useState(null)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [facts, setFacts] = useState([])
  const [panel, setPanel] = useState(null) // {tab: 'source'|'gap'|'tracker', citation}
  const [tick, setTick] = useState(0)
  const [cfg, setCfg] = useState({})
  const [provider, setProvider] = useState('openai')
  const [dark, setDark] = useState(localStorage.getItem('theme') === 'dark')
  const endRef = useRef(null)

  useEffect(() => { document.documentElement.dataset.theme = dark ? 'dark' : 'light'; localStorage.setItem('theme', dark ? 'dark' : 'light') }, [dark])
  useEffect(() => { fetch('/api/roles').then((r) => r.json()).then(setRoles).catch(() => {}); fetch('/api/config').then((r) => r.json()).then(setCfg).catch(() => {}) }, [])
  useEffect(() => { localStorage.setItem('role', role) }, [role])
  const refresh = useCallback(() => {
    if (!user) return
    get('/api/sessions', user).then(setSessions).catch(() => {})
    get('/api/memory', user).then((m) => setFacts(m.facts)).catch(() => {})
  }, [user])
  useEffect(() => { if (user) localStorage.setItem('handle', user); setSid(null); setMessages([]); setPanel(null); refresh() }, [user, refresh])
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages])

  const openSession = async (id) => {
    setSid(id); setPanel(null)
    const msgs = await get(`/api/sessions/${id}`, user)
    setMessages(msgs.map((m) => ({ ...m, mlflow_url: cfg.mlflow_url, experiment_id: cfg.experiment_id })))
  }
  const delSession = async (id) => {
    await fetch(`/api/sessions/${id}`, { method: 'DELETE', headers: headers(user) })
    if (id === sid) { setSid(null); setMessages([]) }
    refresh()
  }
  const onCite = (m, n) => {
    const c = (m.sources || m.citations || []).find((x) => x.n === n) || (m.citations || []).find((x) => x.n === n)
    if (c) setPanel({ tab: 'source', citation: c })
  }
  const onFeedback = (m, positive, comment) =>
    fetch('/api/feedback', { method: 'POST', headers: headers(user), body: JSON.stringify({ trace_id: m.trace_id, positive, comment }) })

  const send = async (text) => {
    const q = (text ?? input).trim()
    if (!q || busy) return
    setInput(''); setBusy(true)
    const base = { mlflow_url: cfg.mlflow_url, experiment_id: cfg.experiment_id }
    setMessages((ms) => [...ms, { role: 'user', content: q }, { role: 'assistant', content: '', tools: [], streaming: true, ...base }])
    const patch = (fn) => setMessages((ms) => { const c = [...ms]; c[c.length - 1] = fn({ ...c[c.length - 1] }); return c })
    try {
      await streamChat(user, { message: q, session_id: sid, provider }, (ev) => {
        if (ev.type === 'session') setSid(ev.session_id)
        else if (ev.type === 'trace') patch((m) => ({ ...m, trace_id: ev.trace_id }))
        else if (ev.type === 'tool_start') patch((m) => ({ ...m, content: '', tools: [...m.tools, { name: ev.name, args: ev.args, done: false }] }))
        else if (ev.type === 'tool_end') patch((m) => ({ ...m, sources: ev.sources, tools: m.tools.map((t, i) => (i === m.tools.length - 1 || t.name === ev.name ? { ...t, done: true } : t)) }))
        else if (ev.type === 'token') patch((m) => ({ ...m, content: m.content + ev.text }))
        else if (ev.type === 'final') patch((m) => ({ ...m, content: ev.answer, citations: ev.citations, sources: ev.sources, trace_id: ev.trace_id, streaming: false,
          tools: m.tools.map((t) => ({ ...t, done: true })) }))
        else if (ev.type === 'error') patch((m) => ({ ...m, streaming: false, error: ev.message }))
      })
    } catch (e) {
      patch((m) => ({ ...m, streaming: false, error: String(e) }))
    } finally { setBusy(false); refresh(); setTick((t) => t + 1); fetch('/api/config').then((r) => r.json()).then(setCfg).catch(() => {}) }
  }

  const signOut = () => { localStorage.removeItem('handle'); setUser(''); setSessions([]); setFacts([]) }
  if (!user) return <SignIn onSignIn={setUser} />
  const roleName = roles.find((r) => r.role_id === role)?.name

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand"><span className="logo">✦</span> Career Pilot</div>
        <button className="new" onClick={() => { setSid(null); setMessages([]); setPanel(null) }}>＋ New chat</button>
        <div className="label">Conversations</div>
        <div className="sessions">
          {sessions.length === 0 && <div className="empty">No conversations yet</div>}
          {sessions.map((s) => (
            <div key={s.session_id} className={`session ${s.session_id === sid ? 'active' : ''}`} onClick={() => openSession(s.session_id)}>
              <span>{s.title}</span>
              <button onClick={(e) => { e.stopPropagation(); delSession(s.session_id) }} aria-label="Delete">×</button>
            </div>
          ))}
        </div>
        <div className="memory">
          <div className="label">What I remember about you</div>
          {facts.length === 0 && <div className="fact">Nothing yet. Tell me what you know and what you want to become.</div>}
          {facts.map((f, i) => <div key={i} className="fact">• {f}</div>)}
          {facts.length > 0 && <button className="link" onClick={() => fetch('/api/memory', { method: 'DELETE', headers: headers(user) }).then(refresh)}>Forget everything</button>}
        </div>
        <div className="userbox">
          <div className="avatar big">{user[0]?.toUpperCase()}</div>
          <div className="who"><b>{user}</b><button className="link" onClick={signOut}>Sign out</button></div>
        </div>
      </aside>

      <main className="main">
        <header className="top">
          <div><b>Career Pilot</b><span className="sub"> · AI and data careers</span></div>
          <div className="controls">
            <button className={`pill btn ${panel?.tab === 'gap' ? 'on' : ''}`} onClick={() => setPanel({ tab: 'gap' })}>🎯 {roleName || 'Target role'}</button>
            <button className={`pill btn ${panel?.tab === 'tracker' ? 'on' : ''}`} onClick={() => setPanel({ tab: 'tracker' })}>🗂 My tracker</button>
            <select value={provider} onChange={(e) => setProvider(e.target.value)} title="LLM provider">
              <option value="openai">OpenAI · {cfg.model || 'gpt-6-luna'}</option>
              <option value="gemini">Gemini</option>
            </select>
            {cfg.cost && <span className="pill" title="Tracked LLM spend (assumed prices)">${cfg.cost.usd?.toFixed(3)}</span>}
            <a className="pill" href={cfg.mlflow_url} target="_blank" rel="noreferrer">MLflow ↗</a>
            <button className="icon" onClick={() => setDark(!dark)} aria-label="Toggle theme">{dark ? '☀' : '☾'}</button>
          </div>
        </header>
        <div className="chat">
          {messages.length === 0 ? (
            <div className="hero">
              <h1>Hi {user}, where do you want to go?</h1>
              <p>Ask about roles, pay, skills, courses or interviews. Answers come from open data (O*NET, the Stack Overflow survey, open courses) with citations, and I only use the skills you tell me about.</p>
              <div className="suggest">{SUGGESTIONS.map((s) => <button key={s} onClick={() => send(s)}>{s}</button>)}</div>
            </div>
          ) : messages.map((m, i) => <Message key={i} m={m} onCite={onCite} onFeedback={onFeedback} />)}
          <div ref={endRef} />
        </div>
        <form className="composer" onSubmit={(e) => { e.preventDefault(); send() }}>
          <textarea rows={1} value={input} placeholder="Ask a question or tell me what you know…" onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send() } }} />
          <button disabled={busy || !input.trim()}>{busy ? '…' : 'Send'}</button>
        </form>
      </main>

      {panel && (
        <aside className="panel">
          <div className="panel-head">
            <div className="tabs">
              <button className={panel.tab === 'source' ? 'on' : ''} onClick={() => panel.citation && setPanel({ ...panel, tab: 'source' })} disabled={!panel.citation}>Source</button>
              <button className={panel.tab === 'gap' ? 'on' : ''} onClick={() => setPanel({ ...panel, tab: 'gap' })}>Skill gap</button>
              <button className={panel.tab === 'tracker' ? 'on' : ''} onClick={() => setPanel({ ...panel, tab: 'tracker' })}>Tracker</button>
            </div>
            <button className="icon" onClick={() => setPanel(null)}>×</button>
          </div>
          {panel.tab === 'source' && panel.citation && (
            <>
              <div className="docid">{TYPE_LABEL[panel.citation.doc_type] || 'Source'} · {panel.citation.doc_id}</div>
              <h3>{panel.citation.title}</h3>
              <div className="section">{panel.citation.section}</div>
              <blockquote>{panel.citation.snippet}</blockquote>
              {panel.citation.url && <a className="srclink" href={panel.citation.url} target="_blank" rel="noreferrer">Open original ↗</a>}
              <div className="score">retrieval score {panel.citation.score}</div>
            </>
          )}
          {panel.tab === 'gap' && <GapPanel user={user} roles={roles} role={role} setRole={setRole} facts={facts} />}
          {panel.tab === 'tracker' && <TrackerPanel user={user} tick={tick} />}
        </aside>
      )}
    </div>
  )
}
