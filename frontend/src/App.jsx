import React, { useState, useEffect } from 'react'

const API_BASE = 'http://localhost:5000'

const PIPELINES = [
  { id: 'rag_fusion', label: 'RAG Fusion', desc: 'Multi-query + Reciprocal Rank Fusion', color: '#6366f1' },
  { id: 'hyde', label: 'HyDE', desc: 'Hypothetical Document Embedding', color: '#8b5cf6' },
  { id: 'crag', label: 'CRAG', desc: 'Corrective RAG with confidence gating', color: '#ec4899' },
  { id: 'graph_rag', label: 'Graph RAG', desc: 'Graph-augmented retrieval', color: '#14b8a6' },
]

export default function App() {
  const [query, setQuery] = useState('')
  const [pipeline, setPipeline] = useState('rag_fusion')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [samples, setSamples] = useState([])

  useEffect(() => {
    fetch(`${API_BASE}/api/samples`)
      .then(r => r.json())
      .then(setSamples)
      .catch(() => {})
  }, [])

  const handleRun = async () => {
    if (!query.trim()) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const res = await fetch(`${API_BASE}/api/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, pipeline }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Unknown error')
      setResult(data)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const activePipeline = PIPELINES.find(p => p.id === pipeline)

  return (
    <div style={styles.page}>
      {/* Header */}
      <header style={styles.header}>
        <h1 style={styles.title}>🔍 RAG Pipeline Explorer</h1>
        <p style={styles.subtitle}>Compare advanced retrieval-augmented generation strategies</p>
      </header>

      <main style={styles.main}>
        {/* Left panel: controls */}
        <section style={styles.controls}>
          {/* Query input */}
          <div style={styles.card}>
            <label style={styles.label}>Your Question</label>
            <textarea
              id="query-input"
              style={styles.textarea}
              rows={3}
              placeholder="e.g. Who directed Inception?"
              value={query}
              onChange={e => setQuery(e.target.value)}
              onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleRun() } }}
            />

            {samples.length > 0 && (
              <div style={{ marginTop: 8 }}>
                <label style={{ ...styles.label, fontSize: 12 }}>Or pick a sample:</label>
                <select
                  id="sample-select"
                  style={styles.select}
                  value=""
                  onChange={e => { setQuery(e.target.value); setResult(null) }}
                >
                  <option value="">— choose —</option>
                  {samples.map((s, i) => (
                    <option key={i} value={s.query}>
                      [{s.domain}] {s.query.slice(0, 70)}{s.query.length > 70 ? '…' : ''}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {/* Pipeline selector */}
          <div style={styles.card}>
            <label style={styles.label}>Pipeline</label>
            <div style={styles.pipelineGrid}>
              {PIPELINES.map(p => (
                <button
                  key={p.id}
                  id={`pipeline-${p.id}`}
                  onClick={() => setPipeline(p.id)}
                  style={{
                    ...styles.pipelineBtn,
                    borderColor: pipeline === p.id ? p.color : '#333',
                    background: pipeline === p.id ? `${p.color}22` : '#1a1a2e',
                    boxShadow: pipeline === p.id ? `0 0 12px ${p.color}44` : 'none',
                  }}
                >
                  <span style={{ ...styles.pipelineName, color: pipeline === p.id ? p.color : '#ccc' }}>{p.label}</span>
                  <span style={styles.pipelineDesc}>{p.desc}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Run button */}
          <button
            id="run-button"
            onClick={handleRun}
            disabled={loading || !query.trim()}
            style={{
              ...styles.runBtn,
              background: loading ? '#333' : `linear-gradient(135deg, ${activePipeline.color}, ${activePipeline.color}bb)`,
              cursor: loading ? 'wait' : 'pointer',
            }}
          >
            {loading ? '⏳ Running…' : '▶  Run Pipeline'}
          </button>

          {error && <div style={styles.error}>⚠ {error}</div>}
        </section>

        {/* Right panel: results */}
        <section style={styles.results}>
          {!result && !loading && (
            <div style={styles.placeholder}>
              <span style={{ fontSize: 48 }}>🚀</span>
              <p>Enter a question and select a pipeline to get started.</p>
            </div>
          )}

          {loading && (
            <div style={styles.placeholder}>
              <div style={styles.spinner} />
              <p>Retrieving & generating…</p>
            </div>
          )}

          {result && (
            <>
              {/* Answer */}
              <div style={{ ...styles.card, borderLeft: `4px solid ${activePipeline.color}` }}>
                <h2 style={{ ...styles.sectionTitle, color: activePipeline.color }}>Answer</h2>
                <p style={styles.answer}>{result.answer}</p>

                {result.confidence && (
                  <span style={{
                    ...styles.badge,
                    background: result.confidence === 'HIGH' ? '#22c55e33' : '#ef444433',
                    color: result.confidence === 'HIGH' ? '#22c55e' : '#ef4444',
                  }}>
                    Confidence: {result.confidence}
                  </span>
                )}
              </div>

              {/* Pipeline-specific info */}
              {result.query_variants && (
                <div style={styles.card}>
                  <h3 style={styles.sectionTitle}>Query Variants</h3>
                  <ul style={styles.variantList}>
                    {result.query_variants.map((v, i) => <li key={i} style={styles.variantItem}>{v}</li>)}
                  </ul>
                </div>
              )}

              {result.hypothetical_doc && (
                <div style={styles.card}>
                  <h3 style={styles.sectionTitle}>Hypothetical Document</h3>
                  <p style={styles.hypoDoc}>{result.hypothetical_doc}</p>
                </div>
              )}

              {/* Retrieved chunks */}
              <div style={styles.card}>
                <h3 style={styles.sectionTitle}>Retrieved Chunks ({result.ranked_passages?.length || 0})</h3>
                {result.ranked_passages?.map((p, i) => (
                  <div key={i} style={styles.chunk}>
                    <div style={styles.chunkHeader}>
                      <span style={styles.chunkRank}>#{i + 1}</span>
                      <span style={styles.chunkScore}>Score: {p.score.toFixed(4)}</span>
                    </div>
                    <p style={styles.chunkText}>{p.text}</p>
                  </div>
                ))}
              </div>
            </>
          )}
        </section>
      </main>
    </div>
  )
}

/* =========================================================================
   Styles
   ========================================================================= */
const styles = {
  page: {
    minHeight: '100vh',
    background: 'linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%)',
    color: '#e0e0e0',
    fontFamily: "'Inter', 'Segoe UI', system-ui, sans-serif",
    margin: 0,
    padding: 0,
  },
  header: {
    textAlign: 'center',
    padding: '32px 16px 16px',
    borderBottom: '1px solid #ffffff10',
  },
  title: {
    margin: 0,
    fontSize: 28,
    fontWeight: 700,
    background: 'linear-gradient(90deg, #6366f1, #ec4899)',
    WebkitBackgroundClip: 'text',
    WebkitTextFillColor: 'transparent',
  },
  subtitle: { margin: '6px 0 0', color: '#888', fontSize: 14 },

  main: {
    display: 'flex',
    gap: 24,
    maxWidth: 1200,
    margin: '24px auto',
    padding: '0 16px',
    flexWrap: 'wrap',
  },
  controls: { flex: '0 0 360px', display: 'flex', flexDirection: 'column', gap: 16 },
  results: { flex: 1, minWidth: 300, display: 'flex', flexDirection: 'column', gap: 16 },

  card: {
    background: '#16162a',
    borderRadius: 12,
    padding: 20,
    border: '1px solid #ffffff0d',
  },
  label: { display: 'block', fontSize: 13, color: '#999', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase', letterSpacing: 1 },
  textarea: {
    width: '100%',
    background: '#1a1a2e',
    border: '1px solid #333',
    borderRadius: 8,
    color: '#eee',
    padding: 12,
    fontSize: 14,
    resize: 'vertical',
    outline: 'none',
    fontFamily: 'inherit',
    boxSizing: 'border-box',
  },
  select: {
    width: '100%',
    background: '#1a1a2e',
    border: '1px solid #333',
    borderRadius: 8,
    color: '#ccc',
    padding: '8px 12px',
    fontSize: 13,
    outline: 'none',
    marginTop: 4,
  },

  pipelineGrid: { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 },
  pipelineBtn: {
    background: '#1a1a2e',
    border: '2px solid #333',
    borderRadius: 10,
    padding: '12px 10px',
    cursor: 'pointer',
    transition: 'all 0.2s',
    textAlign: 'left',
  },
  pipelineName: { display: 'block', fontSize: 14, fontWeight: 600 },
  pipelineDesc: { display: 'block', fontSize: 11, color: '#777', marginTop: 2 },

  runBtn: {
    width: '100%',
    padding: '14px 0',
    borderRadius: 10,
    border: 'none',
    color: '#fff',
    fontSize: 16,
    fontWeight: 700,
    letterSpacing: 0.5,
    transition: 'all 0.2s',
  },
  error: {
    background: '#ef444422',
    color: '#ef4444',
    padding: 12,
    borderRadius: 8,
    fontSize: 13,
  },

  placeholder: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    justifyContent: 'center',
    height: 300,
    color: '#555',
    fontSize: 15,
    gap: 12,
  },
  spinner: {
    width: 36,
    height: 36,
    border: '4px solid #333',
    borderTop: '4px solid #6366f1',
    borderRadius: '50%',
    animation: 'spin 1s linear infinite',
  },

  sectionTitle: { margin: '0 0 12px', fontSize: 16, fontWeight: 600, color: '#ccc' },
  answer: { fontSize: 15, lineHeight: 1.7, color: '#f0f0f0', whiteSpace: 'pre-wrap' },
  badge: { display: 'inline-block', padding: '4px 10px', borderRadius: 6, fontSize: 12, fontWeight: 600, marginTop: 8 },

  variantList: { listStyle: 'none', padding: 0, margin: 0 },
  variantItem: {
    padding: '6px 10px',
    margin: '4px 0',
    background: '#1a1a2e',
    borderRadius: 6,
    fontSize: 13,
    color: '#bbb',
    borderLeft: '3px solid #6366f1',
  },
  hypoDoc: {
    fontSize: 13,
    lineHeight: 1.6,
    color: '#aaa',
    fontStyle: 'italic',
    background: '#1a1a2e',
    padding: 12,
    borderRadius: 8,
  },

  chunk: {
    background: '#1a1a2e',
    borderRadius: 8,
    padding: 14,
    marginBottom: 10,
    border: '1px solid #ffffff08',
  },
  chunkHeader: { display: 'flex', justifyContent: 'space-between', marginBottom: 6 },
  chunkRank: { fontWeight: 700, fontSize: 13, color: '#6366f1' },
  chunkScore: { fontSize: 12, color: '#888', fontFamily: 'monospace' },
  chunkText: { fontSize: 13, lineHeight: 1.6, color: '#ccc', margin: 0 },
}
