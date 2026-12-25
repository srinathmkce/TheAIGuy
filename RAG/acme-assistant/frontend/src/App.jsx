import { useEffect, useRef, useState, useCallback } from 'react'
import ReactMarkdown from 'react-markdown'
import { get, headers, streamChat } from './api.js'

const SUGGESTIONS = [
  'How many vacation days do I have left?',
  'I want to work from Spain for 3 weeks. What do I need?',
  'Who approves a travel policy exception for a $3,200 trip?',
  'My laptop was stolen. Please open a ticket.',
]
const TOOL_LABEL = {
  search_policies: 'Searching policies', query_employee_db: 'Checking your HR record', load_skill: 'Loading skill',
  create_ticket: 'Creating ticket', get_ticket_status: 'Checking ticket', calculate_leave_entitlement: 'Calculating entitlement',
}

function withCitations(text, onCite) {
  // turn [1] markers into clickable chips by splitting on the pattern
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
  return (
    <div className={`msg ${m.role}`}>
      <div className="avatar">{m.role === 'user' ? 'You' : 'A'}</div>
      <div className="bubble">
        {m.tools?.length > 0 && (
          <div className="tools">
            {m.tools.map((t, i) => (
              <span key={i} className={`chip ${t.done === false ? 'running' : ''}`} title={JSON.stringify(t.args)}>
                {t.done === false ? <i className="spin" /> : '✓'} {TOOL_LABEL[t.name] || t.name}
                {t.args?.query ? <em> “{t.args.query}”</em> : null}
              </span>
            ))}
          </div>
        )}
        {m.content ? (
          <div className="md">
            <ReactMarkdown components={{ p: ({ children }) => <p>{[].concat(children).map((c, i) => <span key={i}>{renderText(c)}</span>)}</p>,
              li: ({ children }) => <li>{[].concat(children).map((c, i) => <span key={i}>{renderText(c)}</span>)}</li> }}>{m.content}</ReactMarkdown>
          </div>
        ) : m.streaming ? <div className="typing"><i /><i /><i /></div> : null}
        {m.error && <div className="error">{m.error}</div>}
        {m.role === 'assistant' && m.citations?.length > 0 && (
          <div className="sources">
            {m.citations.map((c) => (
              <button key={c.n} className="source" onClick={() => onCite(m, c.n)}>
                <b>{c.n}</b> {c.doc_id} · {c.title}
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

export default function App() {
  const [users, setUsers] = useState([])
  const [user, setUser] = useState(localStorage.getItem('user') || 'E001')
  const [sessions, setSessions] = useState([])
  const [sid, setSid] = useState(null)
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [facts, setFacts] = useState([])
  const [panel, setPanel] = useState(null) // {citation}
  const [cfg, setCfg] = useState({})
  const [provider, setProvider] = useState('openai')
  const [dark, setDark] = useState(localStorage.getItem('theme') === 'dark')
  const endRef = useRef(null)

  useEffect(() => { document.documentElement.dataset.theme = dark ? 'dark' : 'light'; localStorage.setItem('theme', dark ? 'dark' : 'light') }, [dark])
  useEffect(() => { fetch('/api/users').then((r) => r.json()).then(setUsers); fetch('/api/config').then((r) => r.json()).then(setCfg) }, [])
  const refresh = useCallback(() => {
    get('/api/sessions', user).then(setSessions).catch(() => {})
    get('/api/memory', user).then((m) => setFacts(m.facts)).catch(() => {})
  }, [user])
  useEffect(() => { localStorage.setItem('user', user); setSid(null); setMessages([]); setPanel(null); refresh() }, [user, refresh])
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
    if (c) setPanel(c)
  }
  const onFeedback = (m, positive, comment) =>
    fetch('/api/feedback', { method: 'POST', headers: headers(user), body: JSON.stringify({ trace_id: m.trace_id, positive, comment }) })

  const send = async (text) => {
    const q = (text ?? input).trim()
    if (!q || busy) return
    setInput(''); setBusy(true); setPanel(null)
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
    } finally { setBusy(false); refresh(); fetch('/api/config').then((r) => r.json()).then(setCfg) }
  }

  const me = users.find((u) => u.employee_id === user)
  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand"><span className="logo">▲</span> Acme Assistant</div>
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
        {facts.length > 0 && (
          <div className="memory">
            <div className="label">What I remember about you</div>
            {facts.map((f, i) => <div key={i} className="fact">{f}</div>)}
            <button className="link" onClick={() => fetch('/api/memory', { method: 'DELETE', headers: headers(user) }).then(refresh)}>Forget everything</button>
          </div>
        )}
        <div className="userbox">
          <div className="avatar big">{me?.name?.[0] || '?'}</div>
          <select value={user} onChange={(e) => setUser(e.target.value)}>
            {users.map((u) => <option key={u.employee_id} value={u.employee_id}>{u.name} · {u.department}</option>)}
          </select>
        </div>
      </aside>

      <main className="main">
        <header className="top">
          <div><b>{me ? `Hi ${me.name.split(' ')[0]}` : 'Acme Assistant'}</b><span className="sub"> · HR, IT & Finance policies</span></div>
          <div className="controls">
            <select value={provider} onChange={(e) => setProvider(e.target.value)} title="LLM provider">
              <option value="openai">OpenAI · {cfg.model || 'gpt-6-luna'}</option>
              <option value="gemini">Gemini</option>
            </select>
            {cfg.cost && <span className="pill" title="Tracked LLM spend">${cfg.cost.usd?.toFixed(3)}</span>}
            <a className="pill" href={cfg.mlflow_url} target="_blank" rel="noreferrer">MLflow ↗</a>
            <button className="icon" onClick={() => setDark(!dark)} aria-label="Toggle theme">{dark ? '☀' : '☾'}</button>
          </div>
        </header>
        <div className="chat">
          {messages.length === 0 ? (
            <div className="hero">
              <h1>What can I help you with?</h1>
              <p>Ask about leave, remote work, expenses, security or your own HR record. Answers are grounded in company policies with citations.</p>
              <div className="suggest">{SUGGESTIONS.map((s) => <button key={s} onClick={() => send(s)}>{s}</button>)}</div>
            </div>
          ) : messages.map((m, i) => <Message key={i} m={m} onCite={onCite} onFeedback={onFeedback} />)}
          <div ref={endRef} />
        </div>
        <form className="composer" onSubmit={(e) => { e.preventDefault(); send() }}>
          <textarea rows={1} value={input} placeholder="Ask a question…" onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send() } }} />
          <button disabled={busy || !input.trim()}>{busy ? '…' : 'Send'}</button>
        </form>
      </main>

      {panel && (
        <aside className="panel">
          <div className="panel-head"><b>Source [{panel.n}]</b><button className="icon" onClick={() => setPanel(null)}>×</button></div>
          <div className="docid">{panel.doc_id}</div>
          <h3>{panel.title}</h3>
          <div className="section">{panel.section}</div>
          <blockquote>{panel.snippet}</blockquote>
          <div className="score">retrieval score {panel.score}</div>
        </aside>
      )}
    </div>
  )
}
