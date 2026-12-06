import { useEffect, useRef, useState, type ChangeEvent, type DragEvent, type FormEvent } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import {
  ArrowDownRight,
  ArrowRight,
  ArrowUpRight,
  ChevronRight,
  CircleHelp,
  Clock3,
  CloudUpload,
  Compass,
  FileImage,
  Flower2,
  Gauge,
  Grid2X2,
  History,
  ImagePlus,
  Leaf,
  LoaderCircle,
  LockKeyhole,
  Menu,
  Plus,
  ScanLine,
  Search,
  ShieldCheck,
  Sparkles,
  Sprout,
  Sun,
  X,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import './app.css'

type PredictionAlternative = {
  class_name: string
  display_label: string
  score: number
}

type Prediction = {
  predicted_class: string
  display_label: string
  score: number
  score_type: 'uncalibrated_softmax' | string
  top_k: PredictionAlternative[]
  filename: string
  latency_ms: number
}

type ScanRecord = {
  id: string
  filename: string
  displayLabel: string
  className: string
  createdAt: number
}

type Page = 'overview' | 'field-guide'
type User = { id: number; name: string; email: string; verified_at: string; created_at: string; is_admin?: boolean }
type GuideClass = { class_name: string; display_label: string; crop: string }
type ActivePanel = 'help' | 'feedback' | 'profile' | 'users' | null
type RegisteredUser = { id: number; name: string; email: string; verified_at: string; created_at: string }

const MAX_FILE_SIZE = 12 * 1024 * 1024
const HISTORY_KEY = 'verdant.scan-history.v1'

const cropGuide = [
  { crop: 'Apple', note: 'Scab, black rot, cedar rust', icon: '🍎', tone: 'coral' },
  { crop: 'Blueberry', note: 'Healthy foliage', icon: '🫐', tone: 'blue' },
  { crop: 'Cherry', note: 'Powdery mildew, healthy', icon: '🍒', tone: 'coral' },
  { crop: 'Corn', note: 'Gray leaf spot, rust, blight', icon: '🌽', tone: 'gold' },
  { crop: 'Grape', note: 'Black rot, Esca, leaf blight', icon: '🍇', tone: 'violet' },
  { crop: 'Orange', note: 'Citrus greening', icon: '🍊', tone: 'gold' },
  { crop: 'Peach', note: 'Bacterial spot, healthy', icon: '🍑', tone: 'coral' },
  { crop: 'Bell pepper', note: 'Bacterial spot, healthy', icon: '🫑', tone: 'green' },
  { crop: 'Potato', note: 'Early blight, late blight, healthy', icon: '🥔', tone: 'gold' },
  { crop: 'Raspberry', note: 'Healthy foliage', icon: '🍓', tone: 'coral' },
  { crop: 'Soybean', note: 'Healthy foliage', icon: '🫘', tone: 'green' },
  { crop: 'Squash', note: 'Powdery mildew', icon: '🎃', tone: 'gold' },
  { crop: 'Strawberry', note: 'Leaf scorch, healthy', icon: '🍓', tone: 'coral' },
  { crop: 'Tomato', note: 'Nine disease and healthy classes', icon: '🍅', tone: 'coral' },
]

function readHistory(userId?: number): ScanRecord[] {
  try {
    return JSON.parse(localStorage.getItem(userId ? `${HISTORY_KEY}.${userId}` : HISTORY_KEY) ?? '[]') as ScanRecord[]
  } catch {
    return []
  }
}

function formatTime(timestamp: number) {
  return new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' }).format(timestamp)
}

function App() {
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [page, setPage] = useState<Page>('overview')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [apiReady, setApiReady] = useState<boolean | null>(null)
  const [query, setQuery] = useState('')
  const [history, setHistory] = useState<ScanRecord[]>(readHistory)
  const [historyUserId, setHistoryUserId] = useState<number | null>(null)
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const [authLoading, setAuthLoading] = useState(true)
  const [user, setUser] = useState<User | null>(null)
  const [authMode, setAuthMode] = useState<'login' | 'register' | 'verify'>('login')
  const [authName, setAuthName] = useState('')
  const [authEmail, setAuthEmail] = useState('')
  const [authPassword, setAuthPassword] = useState('')
  const [authCode, setAuthCode] = useState('')
  const [authBusy, setAuthBusy] = useState(false)
  const [authResending, setAuthResending] = useState(false)
  const [authError, setAuthError] = useState('')
  const [authNotice, setAuthNotice] = useState('')
  const [activePanel, setActivePanel] = useState<ActivePanel>(null)
  const [feedbackCategory, setFeedbackCategory] = useState('Suggestion')
  const [feedbackMessage, setFeedbackMessage] = useState('')
  const [feedbackState, setFeedbackState] = useState('')
  const [guideClasses, setGuideClasses] = useState<GuideClass[]>([])
  const [guideError, setGuideError] = useState('')
  const [selectedCrop, setSelectedCrop] = useState<(typeof cropGuide)[number] | null>(null)
  const [selectedScan, setSelectedScan] = useState<ScanRecord | null>(null)
  const [registeredUsers, setRegisteredUsers] = useState<RegisteredUser[]>([])
  const [usersError, setUsersError] = useState('')

  useEffect(() => {
    let active = true
    const refresh = () => fetch('/api/health')
      .then((response) => {
        if (!response.ok) throw new Error('API unavailable')
        return response.json()
      })
      .then((data: { status?: string }) => active && setApiReady(data.status === 'ready'))
      .catch(() => active && setApiReady(false))
    void refresh()
    const timer = window.setInterval(refresh, 15000)
    fetch('/api/auth/me')
      .then((response) => response.json())
      .then((data: { authenticated?: boolean; user?: User | null }) => {
        if (active && data.authenticated && data.user) setUser(data.user)
      })
      .catch(() => undefined)
      .finally(() => active && setAuthLoading(false))
    return () => { active = false; window.clearInterval(timer) }
  }, [])

  useEffect(() => {
    if (user && historyUserId === user.id) localStorage.setItem(`${HISTORY_KEY}.${user.id}`, JSON.stringify(history))
  }, [history, historyUserId, user])

  useEffect(() => {
    setHistory(user ? readHistory(user.id) : [])
    setHistoryUserId(user?.id ?? null)
  }, [user?.id])

  useEffect(() => {
    if (!user || page !== 'field-guide') return
    let active = true
    fetch('/api/classes')
      .then(async (response) => {
        if (!response.ok) throw new Error('Could not load the model’s class list.')
        return response.json() as Promise<{ classes: GuideClass[] }>
      })
      .then((data) => active && setGuideClasses(data.classes))
      .catch((caught: unknown) => active && setGuideError(caught instanceof Error ? caught.message : 'Field guide is unavailable.'))
    return () => { active = false }
  }, [page, user])

  useEffect(() => {
    if (activePanel !== 'users') return
    let active = true
    fetch('/api/admin/users')
      .then(async (response) => {
        const data = await response.json() as { users?: RegisteredUser[]; detail?: string }
        if (!response.ok) throw new Error(data.detail ?? 'Could not load accounts.')
        return data
      })
      .then((data) => active && setRegisteredUsers(data.users ?? []))
      .catch((caught: unknown) => active && setUsersError(caught instanceof Error ? caught.message : 'Could not load accounts.'))
    return () => { active = false }
  }, [activePanel])

  useEffect(() => {
    if (!activePanel && !selectedCrop && !selectedScan) return
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { setActivePanel(null); setSelectedCrop(null); setSelectedScan(null) }
    }
    window.addEventListener('keydown', closeOnEscape)
    return () => window.removeEventListener('keydown', closeOnEscape)
  }, [activePanel, selectedCrop, selectedScan])

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
  }, [previewUrl])

  const chooseFile = (file?: File) => {
    if (!file) return
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      setError('Choose a JPEG, PNG, or WebP image.')
      return
    }
    if (file.size > MAX_FILE_SIZE) {
      setError('This image is larger than 12 MB. Choose a smaller file.')
      return
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
    setPrediction(null)
    setError(null)
  }

  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    chooseFile(event.target.files?.[0])
    event.target.value = ''
  }

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setIsDragging(false)
    chooseFile(event.dataTransfer.files?.[0])
  }

  const clearSelection = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setSelectedFile(null)
    setPreviewUrl(null)
    setPrediction(null)
    setError(null)
  }

  const analyzeImage = async () => {
    if (!selectedFile) return
    setIsAnalyzing(true)
    setError(null)
    setPrediction(null)
    try {
      const form = new FormData()
      form.append('file', selectedFile)
      const response = await fetch('/api/predict', { method: 'POST', body: form })
      const payload = await response.json() as Prediction | { detail?: string }
      if (!response.ok) throw new Error('detail' in payload ? payload.detail : 'Could not analyze this image.')
      const result = payload as Prediction
      setPrediction(result)
      setApiReady(true)
      setHistory((items) => [{
        id: `${Date.now()}-${selectedFile.name}`,
        filename: selectedFile.name,
        displayLabel: result.display_label,
        className: result.predicted_class,
        createdAt: Date.now(),
      }, ...items].slice(0, 5))
    } catch (caught) {
      setApiReady(false)
      setError(caught instanceof Error ? caught.message : 'The local prediction service could not be reached.')
    } finally {
      setIsAnalyzing(false)
    }
  }

  const submitAuth = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setAuthBusy(true)
    setAuthError('')
    setAuthNotice('')
    try {
      const endpoint = authMode === 'register' ? '/api/auth/register' : authMode === 'verify' ? '/api/auth/verify' : '/api/auth/login'
      const body = authMode === 'register'
        ? { name: authName.trim(), email: authEmail.trim(), password: authPassword }
        : authMode === 'verify'
          ? { email: authEmail.trim(), code: authCode.trim() }
          : { email: authEmail.trim(), password: authPassword }
      const response = await fetch(endpoint, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      const payload = await response.json() as { message?: string; detail?: string; user?: User }
      if (!response.ok) throw new Error(payload.detail ?? 'Could not complete that request.')
      if (authMode === 'register') {
        setAuthMode('verify')
        setAuthNotice(payload.message ?? 'Enter the verification code to finish creating your account.')
      } else if (payload.user) {
        setUser(payload.user)
        setAuthPassword('')
        setAuthCode('')
      }
    } catch (caught) {
      setAuthError(caught instanceof Error ? caught.message : 'The account service could not be reached.')
    } finally {
      setAuthBusy(false)
    }
  }

  const resendAuthCode = async () => {
    setAuthResending(true)
    setAuthError('')
    setAuthNotice('')
    try {
      const response = await fetch('/api/auth/resend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: authEmail.trim() }),
      })
      const payload = await response.json() as { message?: string; detail?: string }
      if (!response.ok) throw new Error(payload.detail ?? 'Could not resend the verification code.')
      setAuthNotice(payload.message ?? 'A new verification code was sent.')
      setAuthCode('')
    } catch (caught) {
      setAuthError(caught instanceof Error ? caught.message : 'The verification code could not be resent.')
    } finally {
      setAuthResending(false)
    }
  }

  const signOut = async () => {
    await fetch('/api/auth/logout', { method: 'POST' }).catch(() => undefined)
    setActivePanel(null)
    setUser(null)
    setPage('overview')
    setAuthMode('login')
    setAuthNotice('You have signed out.')
  }

  const sendFeedback = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setFeedbackState('Sending…')
    try {
      const response = await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ category: feedbackCategory, message: feedbackMessage.trim() }),
      })
      const payload = await response.json() as { detail?: string; message?: string }
      if (!response.ok) throw new Error(payload.detail ?? 'Feedback could not be saved.')
      setFeedbackState(payload.message ?? 'Feedback saved.')
      setFeedbackMessage('')
    } catch (caught) {
      setFeedbackState(caught instanceof Error ? caught.message : 'Feedback could not be saved.')
    }
  }

  const showScan = () => {
    setPage('overview')
    setMobileNavOpen(false)
    window.setTimeout(() => document.getElementById('scan-station')?.scrollIntoView({ behavior: 'smooth', block: 'center' }), 50)
  }

  const showHistory = () => {
    setPage('overview')
    setMobileNavOpen(false)
    window.setTimeout(() => document.getElementById('recent-scans')?.scrollIntoView({ behavior: 'smooth', block: 'center' }), 50)
  }

  const isHealthy = prediction?.predicted_class.toLowerCase().endsWith('healthy') ?? false
  const visibleCrops = cropGuide.filter((item) => `${item.crop} ${item.note}`.toLowerCase().includes(query.toLowerCase()))
  const selectedCropConditions = selectedCrop ? guideClasses.filter((entry) => {
    const crop = entry.crop === 'Pepper' ? 'Bell pepper' : entry.crop
    return crop.toLowerCase() === selectedCrop.crop.toLowerCase()
  }) : []

  if (authLoading || !user) return <AuthGate
    loading={authLoading}
    mode={authMode}
    setMode={(mode) => { setAuthMode(mode); setAuthError(''); setAuthNotice('') }}
    name={authName}
    setName={setAuthName}
    email={authEmail}
    setEmail={setAuthEmail}
    password={authPassword}
    setPassword={setAuthPassword}
    code={authCode}
    setCode={setAuthCode}
    busy={authBusy}
    resending={authResending}
    error={authError}
    notice={authNotice}
    resend={resendAuthCode}
    submit={submitAuth}
  />

  return (
    <div className="app-shell">
      <div className="ambient ambient-one" aria-hidden="true" />
      <div className="ambient ambient-two" aria-hidden="true" />
      <aside className={`sidebar ${mobileNavOpen ? 'sidebar-open' : ''}`}>
        <a className="brand" href="#top" onClick={() => setPage('overview')}>
          <span className="brand-mark"><Leaf size={20} strokeWidth={2.1} /></span>
          <span className="brand-copy"><strong>verdant</strong><small>FIELD INTELLIGENCE</small></span>
        </a>

        <button className="workspace-switcher" onClick={() => setActivePanel('profile')} aria-label="Open account details">
          <span className="workspace-avatar">R</span>
          <span><strong>{user.name}’s garden</strong><small>Personal workspace</small></span>
          <ChevronRight size={15} className="switcher-chevron" />
        </button>

        <div className="nav-label">WORKSPACE</div>
        <nav className="primary-nav" aria-label="Main navigation">
          <button className={`nav-link ${page === 'overview' ? 'active' : ''}`} onClick={() => { setPage('overview'); setMobileNavOpen(false) }}>
            <Grid2X2 size={17} /><span>Overview</span><span className="nav-active-dot" />
          </button>
          <button className="nav-link" onClick={showScan}><ScanLine size={17} /><span>New scan</span><span className="nav-shortcut">N</span></button>
          <button className="nav-link" onClick={showHistory}><History size={17} /><span>Scan history</span>{history.length > 0 && <span className="nav-count">{history.length}</span>}</button>
          <button className={`nav-link ${page === 'field-guide' ? 'active' : ''}`} onClick={() => { setPage('field-guide'); setMobileNavOpen(false) }}>
            <Compass size={17} /><span>Field guide</span><ChevronRight size={14} className="nav-arrow" />
          </button>
        </nav>

        <div className="nav-label nav-label-secondary">YOUR SPACE</div>
        <div className="garden-card">
          <div className="garden-card-top"><span className="garden-icon"><Flower2 size={15} /></span><span className="garden-status"><i /> PRIVATE</span></div>
          <strong>A calmer way to grow.</strong>
          <p>Your images stay on this device while the local model does its work.</p>
          <div className="garden-card-orbit orbit-one" />
          <div className="garden-card-orbit orbit-two" />
        </div>

        <div className="sidebar-bottom">
          <button className="nav-link" onClick={() => setActivePanel('help')}><CircleHelp size={17} /><span>Help & feedback</span><ArrowUpRight size={14} className="nav-arrow" /></button>
          <div className="profile-row">
            <div className="profile-avatar">{user.name.slice(0, 1).toUpperCase()}</div>
            <div className="profile-copy"><strong>{user.name}</strong><small>Verified account</small></div>
            <button className="profile-menu" aria-label="Open profile menu" onClick={() => setActivePanel('profile')}><Menu size={17} /></button>
          </div>
        </div>
      </aside>

      <main className="main-content" id="top">
        <header className="topbar">
          <button className="mobile-menu" onClick={() => setMobileNavOpen((open) => !open)} aria-label="Toggle navigation"><Menu size={20} /></button>
          <div className="breadcrumbs"><span>Workspace</span><ChevronRight size={13} /><strong>{page === 'overview' ? 'Overview' : 'Field guide'}</strong></div>
          <div className="topbar-actions">
            <div className={`service-pill ${apiReady === false ? 'service-offline' : ''}`}>
              <span className="service-dot" />
              <span>{apiReady === null ? 'Getting ready' : apiReady ? 'Ready to scan' : 'Scan service offline'}</span>
            </div>
            <button className="topbar-icon" aria-label="Search field guide" onClick={() => { setPage('field-guide'); setTimeout(() => document.getElementById('crop-search')?.focus(), 80) }}><Search size={18} /></button>
            <button className="topbar-avatar" aria-label="Open account details" onClick={() => setActivePanel('profile')}>{user.name.slice(0, 1).toUpperCase()}</button>
          </div>
        </header>

        <AnimatePresence mode="wait">
          {page === 'overview' ? (
            <motion.div className="page-body" key="overview" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.28, ease: 'easeOut' }}>
              <section className="welcome-row">
                <div className="welcome-copy">
                  <div className="eyebrow"><span className="eyebrow-line" /> YOUR GARDEN, IN FOCUS</div>
                  <h1>A little more <em>clarity</em><br />for every leaf.</h1>
                  <p>Bring a leaf into view. Get a thoughtful read on what it might be telling you.</p>
                  <div className="welcome-actions">
                    <Button size="lg" className="primary-action" onClick={showScan}><Plus size={17} /> Start a new scan <ArrowRight size={16} /></Button>
                    <div className="last-check"><span className="sun-disc"><Sun size={15} /></span><span>Take a closer look<br /><strong>One leaf at a time</strong></span></div>
                  </div>
                </div>
                <div className="welcome-art" aria-hidden="true">
                  <div className="art-ambient" />
                  <div className="art-label"><span>FIELD NOTE</span><b>№ 014</b></div>
                  <svg className="hero-leaf" viewBox="0 0 340 300" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d="M41 236C77 88 195 28 302 37C296 152 223 266 81 270C63 269 50 257 41 236Z" fill="url(#leafFill)" stroke="#507661" strokeWidth="1.4" />
                    <path d="M55 252C126 187 204 117 293 45M106 206L99 138M147 171L142 99M189 138L190 81M225 109L237 69M111 202L61 187M152 167L93 164M192 136L128 143M229 106L173 121" stroke="#789A79" strokeWidth="1.2" strokeLinecap="round" />
                    <path d="M39 266C95 216 131 190 185 146" stroke="#C9DCA0" strokeWidth="2" strokeLinecap="round" />
                    <defs><linearGradient id="leafFill" x1="73" y1="244" x2="289" y2="50" gradientUnits="userSpaceOnUse"><stop stopColor="#94AB70" /><stop offset=".53" stopColor="#557E5D" /><stop offset="1" stopColor="#254B3B" /></linearGradient></defs>
                  </svg>
                  <div className="art-stamp"><span>01</span><span>PLANT<br />HEALTH</span><span className="stamp-line" /></div>
                  <div className="art-orbit orbit-a" /><div className="art-orbit orbit-b" />
                  <div className="art-caption"><span>GROW WITH<br />GOOD INSTINCTS</span><ArrowDownRight size={17} /></div>
                </div>
              </section>

              <section className="metric-strip" aria-label="Workspace summary">
                <div className="metric-item"><span className="metric-icon mint"><ScanLine size={17} /></span><div><strong>38</strong><span>conditions in view</span></div><span className="metric-note">MODEL COVERAGE</span></div>
                <div className="metric-item"><span className="metric-icon peach"><Sprout size={17} /></span><div><strong>14</strong><span>crop families</span></div><span className="metric-note">FIELD GUIDE</span></div>
                <div className="metric-item"><span className="metric-icon lavender"><LockKeyhole size={16} /></span><div><strong>On-device</strong><span>private image analysis</span></div><span className="metric-note">LOCAL FIRST</span></div>
                <div className="metric-weather"><div className="weather-sun"><Sun size={19} /></div><div><span>GOOD DAY TO GROW</span><strong>Keep looking closer.</strong></div><div className="weather-rays" /></div>
              </section>

              <div className="section-heading" id="scan-station">
                <div><div className="eyebrow"><span className="eyebrow-line" /> THE SCAN STATION</div><h2>What are you noticing?</h2></div>
                <div className="step-indicator"><span>01</span><i /><span>02</span><i /><span>03</span><small>SELECT · SCAN · LEARN</small></div>
              </div>

              <section className="scan-grid">
                <motion.div className={`scan-card ${isDragging ? 'is-dragging' : ''} ${previewUrl ? 'has-preview' : ''}`} layout onDragOver={(event) => { event.preventDefault(); setIsDragging(true) }} onDragLeave={() => setIsDragging(false)} onDrop={onDrop}>
                  <div className="scan-card-header"><div><span className="card-kicker">A FRESH PERSPECTIVE</span><h3>Choose a leaf to explore</h3></div><button className="round-help" aria-label="Image requirements" title="JPEG, PNG or WebP · up to 12 MB" onClick={() => setActivePanel('help')}><CircleHelp size={16} /></button></div>
                  <input ref={fileInputRef} className="visually-hidden" type="file" accept="image/jpeg,image/png,image/webp" onChange={onFileChange} />
                  <AnimatePresence mode="wait">
                    {previewUrl ? (
                      <motion.div key="preview" className="preview-frame" initial={{ opacity: 0, scale: .98 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }} transition={{ duration: .25 }}>
                        <img src={previewUrl} alt="Selected leaf for analysis" />
                        <div className="preview-vignette" />
                        <div className="preview-tag"><span className="tiny-leaf"><Leaf size={13} /></span> LEAF IMAGE</div>
                        <button className="remove-image" onClick={clearSelection} aria-label="Remove selected image"><X size={16} /></button>
                        {isAnalyzing && <div className="scan-overlay"><div className="scan-reticle"><span /><span /><span /><span /></div><motion.div className="scan-beam" animate={{ top: ['12%', '88%', '12%'] }} transition={{ duration: 2.3, repeat: Infinity, ease: 'easeInOut' }} /><div className="scan-live"><i /> READING LEAF DETAILS</div></div>}
                      </motion.div>
                    ) : (
                      <motion.button key="upload" className="drop-zone" onClick={() => fileInputRef.current?.click()} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                        <span className="drop-icon"><CloudUpload size={21} /></span>
                        <strong>Drop your image here</strong>
                        <span className="drop-sub">or <u>browse files</u> from your device</span>
                        <span className="drop-formats"><FileImage size={13} /> JPG, PNG, WEBP <i /> UP TO 12 MB</span>
                        <span className="drop-corner corner-tl" /><span className="drop-corner corner-tr" /><span className="drop-corner corner-bl" /><span className="drop-corner corner-br" />
                      </motion.button>
                    )}
                  </AnimatePresence>
                  <div className="scan-card-footer">
                    <div className="upload-note"><ShieldCheck size={15} /><span>Your image stays on this device.</span></div>
                    {previewUrl ? <span className="selected-filename">{selectedFile?.name}</span> : <button className="sample-link" onClick={() => fileInputRef.current?.click()}><ImagePlus size={14} /> Choose an image <ChevronRight size={13} /></button>}
                  </div>
                  {error && <motion.div className="error-message" role="alert" initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }}><CircleHelp size={15} /> {error}</motion.div>}
                  <div className="scan-action-row">
                    <div className="local-model-note"><span className={`model-pulse ${apiReady === false ? 'offline' : ''}`} /><span><strong>Plant health scan</strong><small>{apiReady === false ? 'Scanning is temporarily unavailable' : 'Ready when you are'}</small></span></div>
                    <Button size="lg" className="analyze-button" disabled={!selectedFile || isAnalyzing || apiReady === false} onClick={analyzeImage}>
                      {isAnalyzing ? <><LoaderCircle className="spin" size={17} /> Reading leaf…</> : <>Analyze image <Sparkles size={16} /></>}
                    </Button>
                  </div>
                </motion.div>

                <motion.aside className={`insight-card ${prediction ? 'has-result' : ''}`} layout>
                  <div className="insight-topline"><span className="card-kicker">YOUR FIELD NOTE</span><span className={`result-status ${prediction ? (isHealthy ? 'status-healthy' : 'status-attention') : ''}`}><i />{prediction ? (isHealthy ? 'LOOKING GOOD' : 'WORTH A CLOSER LOOK') : 'WAITING FOR A LEAF'}</span></div>
                  <AnimatePresence mode="wait">
                    {prediction ? (
                      <motion.div key="result" className="result-content" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }} transition={{ duration: .28 }}>
                        <div className={`result-emblem ${isHealthy ? '' : 'emblem-attention'}`}><Leaf size={25} /><span className="emblem-sparkle">✳</span></div>
                        <span className="result-overline">TOP MATCH · {prediction.filename}</span>
                        <h3>{prediction.display_label}</h3>
                        <div className="result-score-row"><span>Model score</span><strong>{(prediction.score * 100).toFixed(1)}<small>%</small></strong></div>
                        <div className="score-track"><motion.span initial={{ width: 0 }} animate={{ width: `${Math.max(4, prediction.score * 100)}%` }} transition={{ duration: .8, ease: 'easeOut', delay: .15 }} /></div>
                        <div className="top-matches-heading"><span>OTHER POSSIBLE MATCHES</span><span>MODEL SCORES</span></div>
                        <div className="top-matches">{prediction.top_k.slice(1).map((match, index) => <div className="match-row" key={match.class_name}><span className="match-rank">0{index + 2}</span><span className="match-name">{match.display_label}</span><span className="match-score">{(match.score * 100).toFixed(1)}%</span></div>)}</div>
                        <div className="result-footnote"><Gauge size={13} /> Scores are model estimates, not calibrated probabilities.</div>
                        <div className="result-meta"><span><Clock3 size={13} /> {(prediction.latency_ms / 1000).toFixed(1)}s local scan</span><span><LockKeyhole size={13} /> Image not saved</span></div>
                      </motion.div>
                    ) : (
                      <motion.div key="empty" className="insight-empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                        <div className="empty-orbit"><div className="empty-orbit-ring ring-one" /><div className="empty-orbit-ring ring-two" /><span><Leaf size={24} /></span><i className="orbit-dot dot-one" /><i className="orbit-dot dot-two" /></div>
                        <h3>A fresh set of eyes<br /><em>starts with one leaf.</em></h3>
                        <p>Choose a clear photo and your local model will look for patterns across 38 plant conditions.</p>
                        <div className="insight-mini-stats"><span><b>14</b> crops</span><i /><span><b>38</b> conditions</span><i /><span><b>Local</b> analysis</span></div>
                        <div className="insight-bottom"><span><span className="privacy-seal"><LockKeyhole size={13} /></span> YOUR PHOTOS STAY YOURS</span><ArrowDownRight size={16} /></div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </motion.aside>
              </section>

              <section className="bottom-grid">
                <div className="recent-card" id="recent-scans">
                  <div className="bottom-card-heading"><div><span className="card-kicker">THE FIELD JOURNAL</span><h3>Recent scans</h3></div><span className="journal-count">{history.length.toString().padStart(2, '0')} / 05</span></div>
                  {history.length ? <div className="scan-history-list">{history.slice(0, 3).map((item) => <button className="history-item" key={item.id} onClick={() => setSelectedScan(item)}><span className="history-leaf"><Leaf size={16} /></span><span className="history-copy"><strong>{item.displayLabel}</strong><small>{item.filename}</small></span><span className="history-time">{formatTime(item.createdAt)}</span><ChevronRight size={14} className="history-chevron" /></button>)}</div> : <div className="history-empty"><span className="history-empty-icon"><History size={18} /></span><span><strong>Your journal starts with a scan.</strong><small>Recent notes stay in this browser, on this device.</small></span><button onClick={showScan}><Plus size={15} /> New scan</button></div>}
                </div>

                <div className="quick-guide-card">
                  <div className="quick-guide-plant"><div className="guide-sun" /><svg viewBox="0 0 130 150" aria-hidden="true"><path d="M65 142V53M65 85C42 78 30 62 31 45C50 46 63 59 65 76M65 105C87 99 99 84 100 68C80 68 67 80 65 96M65 62C77 51 79 36 71 24C57 34 55 47 65 62" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg><span className="guide-ground" /></div>
                  <div className="quick-guide-copy"><span className="card-kicker">A NOTE FOR THE GARDEN</span><h3>Good light makes<br />a clearer picture.</h3><p>Natural, even light can help your leaf details come through.</p><button onClick={() => setPage('field-guide')}>Explore the field guide <ArrowRight size={14} /></button></div>
                  <span className="guide-note-number">02</span>
                </div>
              </section>

              <footer className="page-footer"><span>MADE FOR CURIOUS GROWERS</span><span><span className="footer-leaf"><Leaf size={13} /></span> Grow with good instincts.</span><span>PLANT HEALTH · WITH CARE</span></footer>
            </motion.div>
          ) : (
            <motion.div className="page-body guide-page" key="guide" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }} transition={{ duration: .28, ease: 'easeOut' }}>
              <section className="guide-hero"><div className="eyebrow"><span className="eyebrow-line" /> A POCKET FIELD GUIDE</div><h1>Know what’s<br /><em>in your garden.</em></h1><p>Explore the crops and conditions covered by your plant guide.</p><div className="guide-hero-stats"><span><b>14</b> crop families</span><i /><span><b>38</b> plant conditions</span></div><div className="guide-illustration"><div className="guide-illustration-orb" /><Sprout size={104} strokeWidth={1.15} /></div></section>
              <section className="guide-library"><div className="guide-library-head"><div><span className="card-kicker">THE COLLECTION</span><h2>Browse by crop</h2></div><label className="guide-search"><Search size={16} /><input id="crop-search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Find a crop…" /></label></div>{guideError && <div className="guide-error" role="alert">{guideError}</div>}<div className="crop-grid">{visibleCrops.map((item, index) => <motion.article className={`crop-card crop-${item.tone}`} key={item.crop} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: index * .035, duration: .25 }}><span className="crop-number">{String(index + 1).padStart(2, '0')}</span><span className="crop-emoji">{item.icon}</span><h3>{item.crop}</h3><p>{item.note}</p><button className="crop-view" onClick={() => setSelectedCrop(item)}>VIEW RECOGNIZED CONDITIONS <ArrowUpRight size={13} /></button></motion.article>)}</div>{visibleCrops.length === 0 && <div className="no-crops">No crops match “{query}”. Try another name.</div>}</section>
              <div className="guide-bottom-note"><span><Sparkles size={16} /></span><p><strong>A thoughtful starting point.</strong> These model readings are best used as a guide for closer observation, not a substitute for expert diagnosis.</p></div>
              <footer className="page-footer"><span>MADE FOR CURIOUS GROWERS</span><span><span className="footer-leaf"><Leaf size={13} /></span> Grow with good instincts.</span><span>PLANT HEALTH · WITH CARE</span></footer>
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      {mobileNavOpen && <button className="mobile-nav-scrim" aria-label="Close navigation" onClick={() => setMobileNavOpen(false)} />}

      {(activePanel || selectedCrop || selectedScan) && <div className="modal-scrim" onMouseDown={(event) => { if (event.target === event.currentTarget) { setActivePanel(null); setSelectedCrop(null); setSelectedScan(null) } }}>
        <motion.section className="dialog-card" role="dialog" aria-modal="true" aria-labelledby="dialog-title" initial={{ opacity: 0, y: 16, scale: .98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 8, scale: .99 }}>
          <button className="dialog-close" aria-label="Close dialog" onClick={() => { setActivePanel(null); setSelectedCrop(null); setSelectedScan(null) }}><X size={18} /></button>
          {activePanel === 'help' && <>
            <span className="card-kicker">HERE WHEN YOU NEED US</span><h2 id="dialog-title">Help & feedback</h2>
            <div className="help-questions"><article><strong>What can I scan?</strong><p>Use a clear JPEG, PNG or WebP photo up to 12 MB. Center one leaf in natural light for the best read.</p></article><article><strong>Where does my image go?</strong><p>Your photo is used to create a scan result, then discarded. The field journal keeps the result and file name, not the photo.</p></article><article><strong>How should I read a result?</strong><p>Scores are estimates and can be wrong. Use them as a prompt for closer inspection, not a confirmed diagnosis.</p></article><article><strong>Why is scanning unavailable?</strong><p>Scanning needs the plant analysis service. Check the status near the top; if it says unavailable, restart the analysis service.</p></article></div>
            <div className="dialog-actions"><Button className="primary-action" onClick={() => { setActivePanel('feedback'); setFeedbackState('') }}>Send feedback <ArrowRight size={15} /></Button></div>
          </>}
          {activePanel === 'feedback' && <>
            <span className="card-kicker">MAKE VERDANT BETTER</span><h2 id="dialog-title">Send feedback</h2>
            <p className="dialog-lede">Your note is saved with your verified account email so the project owner can follow up.</p>
            <form className="feedback-form" onSubmit={sendFeedback}><label>What is this about?<select value={feedbackCategory} onChange={(event) => setFeedbackCategory(event.target.value)}><option>Suggestion</option><option>Bug report</option><option>Model result</option><option>Accessibility</option></select></label><label>Your note<textarea value={feedbackMessage} onChange={(event) => setFeedbackMessage(event.target.value)} minLength={10} maxLength={2000} required placeholder="Tell us what happened or what you would improve…" /></label><div className="feedback-submit"><span role="status">{feedbackState}</span><Button type="submit" className="primary-action" disabled={feedbackState === 'Sending…'}>Save feedback <ArrowRight size={15} /></Button></div></form>
          </>}
          {activePanel === 'profile' && <>
            <span className="card-kicker">YOUR ACCOUNT</span><h2 id="dialog-title">Garden keeper</h2>
            <div className="account-card"><span className="account-avatar">{user.name.slice(0, 1).toUpperCase()}</span><div><strong>{user.name}</strong><small>{user.email}</small></div><ShieldCheck size={17} /></div>
            <p className="dialog-lede">Email verified {new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' }).format(new Date(user.verified_at))}.</p>
            <div className="dialog-actions">{user.is_admin && <Button variant="outline" onClick={() => { setUsersError(''); setActivePanel('users') }}>View registered users</Button>}<Button variant="outline" onClick={() => void signOut()}>Sign out</Button></div>
          </>}
          {activePanel === 'users' && <>
            <span className="card-kicker">PROJECT OWNER</span><h2 id="dialog-title">Registered users</h2>
            <p className="dialog-lede">Verified accounts created for this project.</p>
            {usersError ? <p className="no-conditions">{usersError}</p> : registeredUsers.length ? <div className="registered-users">{registeredUsers.map((account) => <article key={account.id}><span className="account-avatar">{account.name.slice(0, 1).toUpperCase()}</span><div><strong>{account.name}</strong><small>{account.email}</small></div><time>{new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' }).format(new Date(account.verified_at))}</time></article>)}</div> : <p className="no-conditions">Loading accounts…</p>}
            <div className="dialog-actions"><Button variant="outline" onClick={() => setActivePanel('profile')}>Back to profile</Button></div>
          </>}
          {selectedCrop && <>
            <span className="card-kicker">FIELD GUIDE · {selectedCrop.crop.toUpperCase()}</span><h2 id="dialog-title">Recognized conditions</h2>
            <p className="dialog-lede">These are the labels available to the current model for {selectedCrop.crop}.</p>
            {selectedCropConditions.length ? <ul className="condition-list">{selectedCropConditions.map((condition) => <li key={condition.class_name}><Leaf size={14} />{condition.display_label.replace(/^.*? · /, '')}</li>)}</ul> : guideClasses.length ? <p className="no-conditions">No classes for this crop were returned by the current model.</p> : <p className="no-conditions">Loading recognized classes…</p>}
            <div className="dialog-actions"><Button className="primary-action" onClick={() => { setSelectedCrop(null); showScan() }}>Scan a leaf <ArrowRight size={15} /></Button></div>
          </>}
          {selectedScan && <>
            <span className="card-kicker">FIELD JOURNAL · {formatTime(selectedScan.createdAt)}</span><h2 id="dialog-title">{selectedScan.displayLabel}</h2>
            <p className="dialog-lede">Scanned file: <strong>{selectedScan.filename}</strong>. The image itself was not saved, so this note keeps the result and scan time only.</p>
            <div className="dialog-actions"><Button className="primary-action" onClick={() => { setSelectedScan(null); showScan() }}>Choose another leaf <ArrowRight size={15} /></Button></div>
          </>}
        </motion.section>
      </div>}
    </div>
  )
}

function AuthGate({
  loading, mode, setMode, name, setName, email, setEmail, password, setPassword,
  code, setCode, busy, resending, error, notice, resend, submit,
}: {
  loading: boolean
  mode: 'login' | 'register' | 'verify'
  setMode: (mode: 'login' | 'register' | 'verify') => void
  name: string
  setName: (value: string) => void
  email: string
  setEmail: (value: string) => void
  password: string
  setPassword: (value: string) => void
  code: string
  setCode: (value: string) => void
  busy: boolean
  resending: boolean
  error: string
  notice: string
  resend: () => void
  submit: (event: FormEvent<HTMLFormElement>) => void
}) {
  const isVerify = mode === 'verify'
  const isRegister = mode === 'register'
  return <main className="auth-page">
    <div className="auth-glow auth-glow-one" /><div className="auth-glow auth-glow-two" />
    <a className="auth-brand" href="#top"><span className="brand-mark"><Leaf size={21} /></span><span className="brand-copy"><strong>verdant</strong><small>FIELD INTELLIGENCE</small></span></a>
    <div className="auth-layout">
      <section className="auth-story"><span className="eyebrow"><span className="eyebrow-line" /> A GARDEN, WITH MORE CLARITY</span><h1>A little more <em>care</em><br />for every leaf.</h1><p>Sign in to keep your field journal and growing notes together.</p><div className="auth-story-art"><div className="auth-story-orbit" /><Sprout size={132} strokeWidth={1.1} /><span>GROW WITH GOOD INSTINCTS</span></div></section>
      <section className="auth-card">
        <div className="auth-card-heading"><span className="card-kicker">{isVerify ? 'ONE LAST STEP' : isRegister ? 'JOIN YOUR GARDEN' : 'WELCOME BACK'}</span><h2>{loading ? 'Checking your account…' : isVerify ? 'Verify your email' : isRegister ? 'Create your account' : 'Sign in to Verdant'}</h2><p>{isVerify ? `Enter the six-digit code sent to ${email}.` : isRegister ? 'Use your name and email to create a verified account.' : 'Your field notes are waiting.'}</p></div>
        {loading ? <div className="auth-loading"><LoaderCircle className="spin" size={20} /> Checking local account…</div> : <form className="auth-form" onSubmit={submit}>
          {isRegister && <label>Your name<input value={name} onChange={(event) => setName(event.target.value)} minLength={2} maxLength={80} required autoComplete="name" placeholder="Garden keeper" /></label>}
          {!isVerify && <label>Email address<input type="email" value={email} onChange={(event) => setEmail(event.target.value)} required autoComplete="email" placeholder="you@example.com" /></label>}
          {isVerify && <label>Verification code<input className="verification-input" inputMode="numeric" pattern="[0-9]{6}" maxLength={6} minLength={6} value={code} onChange={(event) => setCode(event.target.value.replace(/\D/g, '').slice(0, 6))} required autoComplete="one-time-code" placeholder="000000" /></label>}
          {!isVerify && <label>Password<input type="password" value={password} onChange={(event) => setPassword(event.target.value)} minLength={isRegister ? 10 : 1} maxLength={128} required autoComplete={isRegister ? 'new-password' : 'current-password'} placeholder={isRegister ? 'At least 10 characters' : 'Your password'} /></label>}
          {error && <div className="auth-message auth-error" role="alert">{error}</div>}
          {notice && <div className="auth-message auth-notice" role="status">{notice}</div>}
          <Button type="submit" size="lg" className="auth-submit" disabled={busy}>{busy && <LoaderCircle className="spin" size={16} />}{busy ? 'Please wait…' : isVerify ? 'Verify and continue' : isRegister ? 'Create account' : 'Sign in'}<ArrowRight size={16} /></Button>
        </form>}
        {!loading && (isVerify ? <div className="auth-switch auth-verify-switch"><span>Didn’t receive the email?</span><button type="button" disabled={busy || resending} onClick={resend}>{resending ? 'Sending…' : 'Resend code'}</button><button type="button" onClick={() => { setMode('register'); setCode('') }}>Back to account details</button></div> : <div className="auth-switch">{isRegister ? 'Already registered?' : 'New to Verdant?'} <button type="button" onClick={() => setMode(isRegister ? 'login' : 'register')}>{isRegister ? 'Sign in' : 'Create an account'}</button></div>)}
      </section>
    </div>
    <footer className="auth-footer"><span>VERDANT · FIELD INTELLIGENCE</span><span>GROW WITH GOOD INSTINCTS</span></footer>
  </main>
}

export default App
