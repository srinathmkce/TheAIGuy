export const headers = (user) => ({ 'Content-Type': 'application/json', 'X-User-Id': user })

export const get = (url, user) => fetch(url, { headers: headers(user) }).then((r) => (r.ok ? r.json() : Promise.reject(r)))

export async function streamChat(user, body, onEvent) {
  const res = await fetch('/api/chat', { method: 'POST', headers: headers(user), body: JSON.stringify(body) })
  if (!res.ok) {
    const detail = (await res.text().catch(() => '')).slice(0, 200)
    const hint = res.status >= 500 && !detail ? ' (backend unreachable or still starting — check the API terminal)' : ''
    throw new Error(`HTTP ${res.status}${detail ? ': ' + detail : ''}${hint}`)
  }
  const reader = res.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    const parts = buf.split('\n\n')
    buf = parts.pop()
    for (const p of parts) if (p.startsWith('data: ')) onEvent(JSON.parse(p.slice(6)))
  }
}
