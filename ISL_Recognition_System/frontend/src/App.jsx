import React, { useEffect, useRef, useState, useCallback } from 'react'
import {
  Camera,
  CameraOff,
  CircleDot,
  Square,
  Volume2,
  Trash2,
  Upload,
  BookOpen,
  ShieldCheck,
  Activity,
  Hand,
  Cpu,
  Database,
  Play,
  Settings as SettingsIcon,
  PlusCircle,
  Menu,
  X,
  RefreshCw,
  CheckCircle2,
  Sparkles,
} from 'lucide-react'

const POLL_INTERVAL_MS = 160

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
]

const PAGE_META = {
  studio: {
    title: 'Live Recognition Studio',
    subtitle: 'Real-time MediaPipe 21-landmark detection with English & Tamil translation.',
  },
  custom: {
    title: 'Add Custom Signs',
    subtitle: 'Create your own signs, add Tamil meanings, and capture live webcam samples.',
  },
  guide: {
    title: 'Gesture Guide',
    subtitle: 'Reference library for built-in ISL signs and your saved custom signs.',
  },
  dataset: {
    title: 'Dataset & AI Training',
    subtitle: 'Collect real signer clips and train MLP, CNN-GRU, and quantized ONNX models.',
  },
  logs: {
    title: 'Evaluation & Session Logs',
    subtitle: 'Held-out model benchmarks and recent recognition session history.',
  },
  settings: {
    title: 'Settings & System Status',
    subtitle: 'Backend connection, AI model, Redis cache, BIS compliance, and diagnostics.',
  },
}

const DEFAULT_CUSTOM_FORM = {
  key: '',
  name: '',
  tamil: '',
  description: '',
  category: 'Custom',
  emoji: '🤟',
  hand_mode: 'one_hand',
}

export default function App() {
  const [activeTab, setActiveTab] = useState('studio')
  const [sidebarOpen, setSidebarOpen] = useState(false)

  // System health (surfaced in Settings)
  const [health, setHealth] = useState({
    status: 'checking',
    bis_compliance: false,
    model_type: 'Checking...',
    redis_connected: false,
    redis_backend: 'Checking...',
  })
  const [configData, setConfigData] = useState({
    modes: [
      { id: 'sentence', label: 'Sentence Mode' },
      { id: 'alphabet', label: 'Alphabet Mode' },
      { id: 'numbers', label: 'Numbers Mode' },
    ],
    languages: ['English', 'Tamil'],
    gesture_guide: {},
    custom_signs: [],
    buffer_duration: 10,
  })

  // Studio & Settings preferences
  const [mode, setMode] = useState('sentence')
  const [language, setLanguage] = useState('English')
  const [engineMode, setEngineMode] = useState('auto')
  const [continuousMode, setContinuousMode] = useState(true)

  // Live capture & recognition state
  const [cameraActive, setCameraActive] = useState(false)
  const [cameraState, setCameraState] = useState('OFF')
  const [decisionReason, setDecisionReason] = useState('Camera is off')
  const [recording, setRecording] = useState(false)
  const [recordingProgress, setRecordingProgress] = useState(0)
  const [annotatedFrame, setAnnotatedFrame] = useState('')
  const [detectedGesture, setDetectedGesture] = useState(null)
  const [confidence, setConfidence] = useState(0)
  const [numHands, setNumHands] = useState(0)
  const [confirmedGestures, setConfirmedGestures] = useState([])
  const [sentence, setSentence] = useState('')
  const [translatedText, setTranslatedText] = useState('')
  const [errorMsg, setErrorMsg] = useState('')
  const [infoMsg, setInfoMsg] = useState('')

  // Diagnostics & Evaluation
  const [diagMetrics, setDiagMetrics] = useState({
    fps: 0,
    inference_ms: 0,
    buffer_length: 0,
    model_type: 'Hybrid (CNN-GRU + Geometric)',
    redis_telemetry: null,
  })
  const [evalReport, setEvalReport] = useState(null)

  // Custom Signs state
  const [customSigns, setCustomSigns] = useState([])
  const [customForm, setCustomForm] = useState(DEFAULT_CUSTOM_FORM)
  const [selectedCustomKey, setSelectedCustomKey] = useState('')
  const [customSearch, setCustomSearch] = useState('')
  const [capturingSample, setCapturingSample] = useState(false)
  const [savingSign, setSavingSign] = useState(false)

  // Dataset & Training state
  const [datasetStatus, setDatasetStatus] = useState({
    total_real_clips: 0,
    total_signers: 0,
    classes: {},
    ready_for_real_training: false,
  })
  const [trainClass, setTrainClass] = useState('GOOD')
  const [trainSigner, setTrainSigner] = useState('signer_real_01')
  const [collectingClip, setCollectingClip] = useState(false)
  const [trainingBusy, setTrainingBusy] = useState(false)

  // Guide & Logs
  const [guideMode, setGuideMode] = useState('sentence')
  const [guideSearch, setGuideSearch] = useState('')
  const [customOnlyFilter, setCustomOnlyFilter] = useState(false)
  const [logsData, setLogsData] = useState({ entries: [], stats: {} })
  const [complianceData, setComplianceData] = useState(null)

  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const overlayRef = useRef(null)
  const streamRef = useRef(null)
  const fileInputRef = useRef(null)
  const inFlightRef = useRef(false)
  const lastHandSeenRef = useRef(Date.now())
  const liveWordsRef = useRef([])

  const fetchAllMeta = useCallback(async () => {
    try {
      const [hRes, cRes, eRes, dRes, csRes] = await Promise.all([
        fetch('/api/health'),
        fetch('/api/config'),
        fetch('/api/evaluation'),
        fetch('/api/dataset/status'),
        fetch('/api/custom_signs'),
      ])
      if (hRes.ok) {
        setHealth(await hRes.json())
      } else {
        setHealth({ status: 'degraded', bis_compliance: false, model_type: 'Unavailable' })
      }
      if (cRes.ok) setConfigData(await cRes.json())
      if (eRes.ok) {
        const eJson = await eRes.json()
        if (eJson.available) setEvalReport(eJson.report)
      }
      if (dRes.ok) setDatasetStatus(await dRes.json())
      if (csRes.ok) {
        const csJson = await csRes.json()
        const list = csJson.signs || []
        setCustomSigns(list)
        if (list.length > 0) {
          setSelectedCustomKey((prev) => prev || list[0].key)
        }
      }
    } catch {
      setHealth({ status: 'offline', bis_compliance: false, model_type: 'Offline', redis_connected: false })
    }
  }, [])

  useEffect(() => {
    fetchAllMeta()
    const id = setInterval(fetchAllMeta, 15000)
    return () => clearInterval(id)
  }, [fetchAllMeta])

  const loadLogsAndCompliance = useCallback(async () => {
    try {
      const [lRes, bRes, eRes] = await Promise.all([
        fetch('/api/logs'),
        fetch('/api/compliance'),
        fetch('/api/evaluation'),
      ])
      if (lRes.ok) setLogsData(await lRes.json())
      if (bRes.ok) setComplianceData(await bRes.json())
      if (eRes.ok) {
        const eJson = await eRes.json()
        if (eJson.available) setEvalReport(eJson.report)
      }
    } catch {
      // Ignore transient offline errors
    }
  }, [])

  useEffect(() => {
    if (activeTab === 'logs' || activeTab === 'settings') {
      loadLogsAndCompliance()
    }
  }, [activeTab, loadLogsAndCompliance])

  const navigate = (tab) => {
    setActiveTab(tab)
    setSidebarOpen(false)
    setErrorMsg('')
    setInfoMsg('')
  }

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    setCameraActive(false)
    setCameraState('OFF')
    setDecisionReason('Camera stopped')
  }, [])

  const startCamera = async () => {
    setErrorMsg('')
    setInfoMsg('')
    setCameraState('STARTING')
    setDecisionReason('Requesting camera permission...')
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraState('ERROR')
      setErrorMsg('Browser camera API is unavailable. Use "Upload Frame (Demo)" to test recognition.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: 'user' },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setCameraActive(true)
      setCameraState('READY')
      setDecisionReason('Camera ready — waiting for sign')
    } catch (err) {
      setCameraState('ERROR')
      setErrorMsg(`Camera access failed: ${err.message}. You can still test with "Upload Frame (Demo)".`)
    }
  }

  useEffect(() => () => stopCamera(), [stopCamera])

  const drawOverlay = useCallback((hands) => {
    const overlay = overlayRef.current
    if (!overlay) return
    const ctx = overlay.getContext('2d')
    ctx.clearRect(0, 0, overlay.width, overlay.height)
    if (!hands || hands.length === 0) return

    for (const hand of hands) {
      const lms = hand.landmarks || []
      if (lms.length < 21) continue
      const color = hand.label === 'Left' ? '#059669' : '#10b981'

      ctx.strokeStyle = color
      ctx.lineWidth = 2.6
      for (const [a, b] of HAND_CONNECTIONS) {
        const pa = lms[a]
        const pb = lms[b]
        ctx.beginPath()
        ctx.moveTo(pa.x * overlay.width, pa.y * overlay.height)
        ctx.lineTo(pb.x * overlay.width, pb.y * overlay.height)
        ctx.stroke()
      }

      ctx.fillStyle = '#ffffff'
      ctx.strokeStyle = '#047857'
      ctx.lineWidth = 1.5
      for (const pt of lms) {
        ctx.beginPath()
        ctx.arc(pt.x * overlay.width, pt.y * overlay.height, 3.6, 0, Math.PI * 2)
        ctx.fill()
        ctx.stroke()
      }
    }
  }, [])

  const captureCurrentFrame = useCallback((w = 320, h = 240, quality = 0.65) => {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas || video.readyState < 2) return null
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    ctx.save()
    ctx.scale(-1, 1)
    ctx.drawImage(video, -canvas.width, 0, canvas.width, canvas.height)
    ctx.restore()
    return canvas.toDataURL('image/jpeg', quality)
  }, [])

  const sendFrameForDetection = useCallback(
    async (dataUrl, isDemo = false) => {
      if (inFlightRef.current) return
      inFlightRef.current = true
      try {
        const res = await fetch('/api/detect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image: dataUrl,
            mode,
            engine_mode: engineMode,
            recording,
            annotated: isDemo,
            is_demo: isDemo,
          }),
        })
        if (!res.ok) {
          const err = await res.json().catch(() => ({}))
          throw new Error(err.error || `Detection failed (${res.status})`)
        }
        const data = await res.json()
        setErrorMsg('')
        setDetectedGesture(data.gesture)
        setConfidence(data.confidence || 0)
        setNumHands(data.num_hands || 0)
        if (!continuousMode || recording) {
          setConfirmedGestures(data.confirmed_gestures || [])
        }
        setRecordingProgress(data.recording_progress || 0)
        setCameraState(data.camera_state || 'READY')
        setDecisionReason(data.decision_reason || '')

        // Auto-Continuous Live Sentence: append accepted signs & auto-speak on pause
        if (continuousMode && !recording && !isDemo) {
          if (data.num_hands > 0) {
            lastHandSeenRef.current = Date.now()
            if (data.accepted && data.gesture) {
              const prev = liveWordsRef.current
              if (prev[prev.length - 1] !== data.gesture) {
                const updated = [...prev, data.gesture]
                liveWordsRef.current = updated
                setConfirmedGestures(updated)
                const pretty = updated
                  .map((w) => w.replace(/_/g, ' ').toLowerCase())
                  .join(' ')
                setSentence(pretty.charAt(0).toUpperCase() + pretty.slice(1) + '.')
              }
            }
          } else if (
            liveWordsRef.current.length > 0 &&
            Date.now() - lastHandSeenRef.current > 1800
          ) {
            const finalSentence = liveWordsRef.current
              .map((w) => w.replace(/_/g, ' ').toLowerCase())
              .join(' ')
            const formatted = finalSentence.charAt(0).toUpperCase() + finalSentence.slice(1) + '.'
            liveWordsRef.current = []
            setSentence(formatted)
            fetch('/api/speak', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ text: formatted, language }),
            })
              .then((r) => (r.ok ? r.json() : null))
              .then((tts) => {
                if (!tts) return
                setTranslatedText(tts.translated || formatted)
                if ('speechSynthesis' in window) {
                  const u = new SpeechSynthesisUtterance(tts.translated || formatted)
                  u.lang = language === 'Tamil' ? 'ta-IN' : 'en-US'
                  window.speechSynthesis.cancel()
                  window.speechSynthesis.speak(u)
                }
              })
              .catch(() => {})
          }
        }

        setDiagMetrics({
          fps: data.fps || 0,
          inference_ms: data.inference_ms || 0,
          buffer_length: data.buffer_length || 0,
          model_type: data.model_type || health.model_type,
          redis_telemetry: data.redis_telemetry || null,
        })
        if (isDemo && data.annotated_image) {
          setAnnotatedFrame(data.annotated_image)
        } else {
          drawOverlay(data.hands)
        }
      } catch (err) {
        setCameraState('ERROR')
        setErrorMsg(err.message)
      } finally {
        inFlightRef.current = false
      }
    },
    [mode, engineMode, recording, continuousMode, language, health.model_type, drawOverlay]
  )

  useEffect(() => {
    if (!cameraActive || activeTab !== 'studio') return
    const timer = setInterval(() => {
      const dataUrl = captureCurrentFrame(320, 240, 0.65)
      if (dataUrl) sendFrameForDetection(dataUrl, false)
    }, POLL_INTERVAL_MS)
    return () => clearInterval(timer)
  }, [cameraActive, activeTab, captureCurrentFrame, sendFrameForDetection])

  const handleStartRecording = async () => {
    setErrorMsg('')
    try {
      const res = await fetch('/api/recording/start', { method: 'POST' })
      if (!res.ok) throw new Error('Unable to start recording')
      setRecording(true)
      setRecordingProgress(0)
      setConfirmedGestures([])
      setSentence('')
      setTranslatedText('')
    } catch (err) {
      setErrorMsg(err.message)
    }
  }

  const handleStopRecording = useCallback(async () => {
    try {
      const res = await fetch('/api/recording/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, language }),
      })
      if (!res.ok) throw new Error('Unable to stop recording')
      const data = await res.json()
      setRecording(false)
      setRecordingProgress(0)
      setSentence(data.sentence || '')
      setConfirmedGestures(data.gestures || [])
    } catch (err) {
      setErrorMsg(err.message)
    }
  }, [mode, language])

  useEffect(() => {
    if (recording && recordingProgress >= 1.0) handleStopRecording()
  }, [recording, recordingProgress, handleStopRecording])

  useEffect(() => {
    if (!sentence || language === 'English') {
      setTranslatedText('')
      return
    }
    let cancelled = false
    fetch('/api/translate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: sentence, language }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (!cancelled && d?.translated) setTranslatedText(d.translated)
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [sentence, language])

  const handleClear = async () => {
    await fetch('/api/recording/clear', { method: 'POST' }).catch(() => {})
    liveWordsRef.current = []
    setRecording(false)
    setRecordingProgress(0)
    setConfirmedGestures([])
    setSentence('')
    setTranslatedText('')
  }

  const handleSpeak = async () => {
    const textToSpeak = sentence || detectedGesture
    if (!textToSpeak) return
    setErrorMsg('')
    try {
      const res = await fetch('/api/speak', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: textToSpeak, language }),
      })
      if (res.ok) {
        const data = await res.json()
        setTranslatedText(data.translated || textToSpeak)
        if ('speechSynthesis' in window) {
          const utter = new SpeechSynthesisUtterance(data.translated || textToSpeak)
          utter.lang = language === 'Tamil' ? 'ta-IN' : 'en-US'
          window.speechSynthesis.cancel()
          window.speechSynthesis.speak(utter)
        }
      }
    } catch (err) {
      setErrorMsg(err.message)
    }
  }

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        sendFrameForDetection(reader.result, true)
      }
    }
    reader.readAsDataURL(file)
    e.target.value = ''
  }

  // Custom Signs handlers
  const handleSaveCustomSign = async (e) => {
    e.preventDefault()
    if (!customForm.name.trim()) {
      setErrorMsg('Please enter a sign name.')
      return
    }
    setErrorMsg('')
    setInfoMsg('')
    setSavingSign(true)
    try {
      const res = await fetch('/api/custom_signs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(customForm),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Failed to save custom sign')
      setInfoMsg(`Saved custom sign "${data.sign.name}" (${data.sign.key}). Now capture 3–5 hand samples below so it is recognized live!`)
      setSelectedCustomKey(data.sign.key)
      setCustomForm(DEFAULT_CUSTOM_FORM)
      await fetchAllMeta()
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setSavingSign(false)
    }
  }

  const handleCaptureSamples = async (count = 1) => {
    if (!selectedCustomKey) {
      setErrorMsg('Select a custom sign first.')
      return
    }
    if (!cameraActive) {
      setErrorMsg('Start the camera first to capture live hand samples.')
      return
    }
    setErrorMsg('')
    setInfoMsg('')
    setCapturingSample(true)
    let savedCount = 0
    let lastErr = ''
    try {
      for (let i = 0; i < count; i++) {
        const frame = captureCurrentFrame(480, 360, 0.8)
        if (!frame) continue
        try {
          const res = await fetch(`/api/custom_signs/${encodeURIComponent(selectedCustomKey)}/sample`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: frame }),
          })
          const data = await res.json()
          if (res.ok) {
            savedCount += 1
          } else {
            lastErr = data.error || 'Sample capture failed'
          }
        } catch (err) {
          lastErr = err.message
        }
        if (count > 1 && i < count - 1) {
          await new Promise((r) => setTimeout(r, 420))
        }
      }
    } finally {
      setCapturingSample(false)
    }
    if (savedCount > 0) {
      setInfoMsg(`Captured ${savedCount} live landmark sample(s) for ${selectedCustomKey}. Ready to test in Live Studio!`)
      await fetchAllMeta()
    } else {
      setErrorMsg(lastErr || 'No hand detected. Show your hand clearly in front of the camera.')
    }
  }

  const handleDeleteCustomSign = async (signKey) => {
    if (!window.confirm(`Delete custom sign "${signKey}" and all its recorded samples?`)) return
    setErrorMsg('')
    try {
      const res = await fetch(`/api/custom_signs/${encodeURIComponent(signKey)}`, {
        method: 'DELETE',
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Delete failed')
      setInfoMsg(`Deleted custom sign "${signKey}".`)
      if (selectedCustomKey === signKey) setSelectedCustomKey('')
      if (customForm.key === signKey) setCustomForm(DEFAULT_CUSTOM_FORM)
      await fetchAllMeta()
    } catch (err) {
      setErrorMsg(err.message)
    }
  }

  const handleToggleCustomSign = async (rec) => {
    setErrorMsg('')
    try {
      const nextEnabled = rec.enabled === false
      const res = await fetch(`/api/custom_signs/${encodeURIComponent(rec.key)}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: nextEnabled }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Update failed')
      setInfoMsg(`"${rec.name}" is now ${nextEnabled ? 'Active' : 'Disabled'} in Live Studio.`)
      await fetchAllMeta()
    } catch (err) {
      setErrorMsg(err.message)
    }
  }

  const handleUndoLastSample = async () => {
    if (!selectedCustomKey) return
    setErrorMsg('')
    try {
      const res = await fetch(`/api/custom_signs/${encodeURIComponent(selectedCustomKey)}/samples/last`, {
        method: 'DELETE',
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Undo failed')
      setInfoMsg(`Removed last sample from ${selectedCustomKey} (${data.sign.sample_count} remaining).`)
      await fetchAllMeta()
    } catch (err) {
      setErrorMsg(err.message)
    }
  }

  const handleClearSamples = async () => {
    if (!selectedCustomKey) return
    if (!window.confirm(`Clear all recorded hand samples for "${selectedCustomKey}"?`)) return
    setErrorMsg('')
    try {
      const res = await fetch(`/api/custom_signs/${encodeURIComponent(selectedCustomKey)}/samples`, {
        method: 'DELETE',
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Clear samples failed')
      setInfoMsg(`Cleared all samples for ${selectedCustomKey}. Record fresh samples to re-calibrate.`)
      await fetchAllMeta()
    } catch (err) {
      setErrorMsg(err.message)
    }
  }

  const handleEditCustomSign = (rec) => {
    setCustomForm({
      key: rec.key,
      name: rec.name,
      tamil: rec.tamil || '',
      description: rec.description || '',
      category: rec.category || 'Custom',
      emoji: rec.emoji || '🤟',
      hand_mode: rec.hand_mode || 'one_hand',
    })
    setSelectedCustomKey(rec.key)
    setInfoMsg(`Altering "${rec.name}" (${rec.key}). Update fields and click "Save Changes (Alter)".`)
  }

  // Dataset & Training handlers
  const handleCollectRealClip = async () => {
    if (!cameraActive) {
      setErrorMsg('Start the camera first before recording a real training clip.')
      return
    }
    setErrorMsg('')
    setInfoMsg('')
    setCollectingClip(true)
    const frames = []
    for (let i = 0; i < 20; i++) {
      const fr = captureCurrentFrame(480, 360, 0.8)
      if (fr) frames.push(fr)
      await new Promise((r) => setTimeout(r, 90))
    }
    try {
      const res = await fetch('/api/dataset/record_clip', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sign_class: trainClass, signer_id: trainSigner, frames }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Failed to save clip')
      setInfoMsg(`Saved ${data.frames_written}-frame clip for ${data.sign_class} (${data.signer_id}) -> ${data.path}`)
      fetchAllMeta()
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setCollectingClip(false)
    }
  }

  const handleRunTraining = async () => {
    setErrorMsg('')
    setInfoMsg('Training MLP Baseline + CNN-GRU + ONNX INT8 + SPOTER Transformer... please wait.')
    setTrainingBusy(true)
    try {
      const res = await fetch('/api/train', { method: 'POST' })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Training failed')
      setInfoMsg(`Training complete! Active Engine: ${data.model_type}. (${data.dataset_message})`)
      if (data.report) setEvalReport(data.report)
      fetchAllMeta()
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setTrainingBusy(false)
    }
  }

  const guideEntries = Object.entries(configData.gesture_guide?.[guideMode] || {}).filter(
    ([key, item]) => {
      if (customOnlyFilter && !item.is_custom) return false
      const q = guideSearch.trim().toLowerCase()
      if (!q) return true
      return (
        key.toLowerCase().includes(q) ||
        item.name?.toLowerCase().includes(q) ||
        item.tamil?.toLowerCase().includes(q) ||
        item.description?.toLowerCase().includes(q)
      )
    }
  )

  const sentenceClasses = Object.keys(configData.gesture_guide?.sentence || {})
  const currentMeta = PAGE_META[activeTab] || PAGE_META.studio
  const isBackendOk = health.status === 'ok'

  return (
    <div className="layout">
      {sidebarOpen && (
        <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} />
      )}

      {/* Persistent Left Sidebar Navigation Bar */}
      <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`} aria-label="Main navigation">
        <div className="sidebar-brand">
          <div className="brand-icon" aria-hidden="true">🤟</div>
          <div>
            <div className="brand-title">RT-STAMP-SLR</div>
            <div className="brand-sub">ISL AI Translator</div>
          </div>
        </div>

        <div className="nav-group">
          <div className="nav-group-label">Workspace</div>
          <button
            className={`nav-item ${activeTab === 'studio' ? 'active' : ''}`}
            onClick={() => navigate('studio')}
          >
            <span className="nav-item-left"><Hand size={17} /> Live Studio</span>
          </button>
          <button
            className={`nav-item ${activeTab === 'custom' ? 'active' : ''}`}
            onClick={() => navigate('custom')}
          >
            <span className="nav-item-left"><PlusCircle size={17} /> Custom Signs</span>
            {customSigns.length > 0 && <span className="nav-pill">{customSigns.length}</span>}
          </button>
          <button
            className={`nav-item ${activeTab === 'guide' ? 'active' : ''}`}
            onClick={() => navigate('guide')}
          >
            <span className="nav-item-left"><BookOpen size={17} /> Gesture Guide</span>
          </button>
        </div>

        <div className="nav-group">
          <div className="nav-group-label">AI &amp; Data</div>
          <button
            className={`nav-item ${activeTab === 'dataset' ? 'active' : ''}`}
            onClick={() => navigate('dataset')}
          >
            <span className="nav-item-left"><Database size={17} /> Dataset &amp; Training</span>
          </button>
          <button
            className={`nav-item ${activeTab === 'logs' ? 'active' : ''}`}
            onClick={() => navigate('logs')}
          >
            <span className="nav-item-left"><Activity size={17} /> Evaluation &amp; Logs</span>
          </button>
        </div>

        <div className="nav-group">
          <div className="nav-group-label">System</div>
          <button
            className={`nav-item ${activeTab === 'settings' ? 'active' : ''}`}
            onClick={() => navigate('settings')}
          >
            <span className="nav-item-left"><SettingsIcon size={17} /> Settings</span>
            <span
              className="dot"
              style={{
                color: isBackendOk ? 'var(--green-light)' : 'var(--danger)',
                boxShadow: 'none',
              }}
              title={isBackendOk ? 'System Healthy' : 'Check Settings'}
            />
          </button>
        </div>

        <div className="sidebar-footer">
          <button
            className="nav-item"
            onClick={() => navigate('settings')}
            style={{ background: 'var(--bg-mint)', color: 'var(--green-dark)' }}
          >
            <span className="nav-item-left">
              <ShieldCheck size={16} />
              {isBackendOk ? 'System Ready' : 'Check Status'}
            </span>
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="main-content">
        <header className="page-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <button
              className="btn btn-secondary btn-sm mobile-menu-btn"
              onClick={() => setSidebarOpen(!sidebarOpen)}
              aria-label="Toggle navigation menu"
            >
              {sidebarOpen ? <X size={18} /> : <Menu size={18} />}
            </button>
            <div>
              <h1>{currentMeta.title}</h1>
              <p>{currentMeta.subtitle}</p>
            </div>
          </div>

          <div className="header-actions">
            <select
              aria-label="Output Language"
              className="select-pill"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
            >
              {configData.languages.map((lang) => (
                <option key={lang} value={lang}>{lang}</option>
              ))}
            </select>
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => navigate('settings')}
              title="Open system status and settings"
            >
              <SettingsIcon size={15} /> Settings
            </button>
          </div>
        </header>

        {errorMsg && <div className="error-banner" role="alert">{errorMsg}</div>}
        {infoMsg && <div className="info-banner" role="status">{infoMsg}</div>}

        {/* Shared hidden video & canvas so camera stays active across tabs */}
        <video ref={videoRef} muted playsInline style={{ display: 'none' }} />
        <canvas ref={canvasRef} style={{ display: 'none' }} />

        {/* ===================== 1. LIVE RECOGNITION STUDIO ===================== */}
        {activeTab === 'studio' && (
          <div className="grid-2">
            <section className="card">
              <div className="card-header">
                <h2 className="card-title"><Camera size={18} /> Camera &amp; Landmark Feed</h2>
                <span className={`badge ${cameraActive ? 'ok' : ''}`}>
                  {cameraActive ? 'Live Preview' : 'Standby'}
                </span>
              </div>

              <div className="subsection">
                <div className="subsection-title">
                  <span>1. Recognition Mode</span>
                  <span>Hands: {numHands}</span>
                </div>
                <div className="controls-row">
                  <select
                    aria-label="Recognition Mode"
                    className="select-pill"
                    value={mode}
                    onChange={(e) => setMode(e.target.value)}
                  >
                    {configData.modes.map((m) => (
                      <option key={m.id} value={m.id}>{m.label}</option>
                    ))}
                  </select>
                  <label className="badge ok" style={{ cursor: 'pointer', minHeight: 40 }}>
                    <input
                      type="checkbox"
                      checked={continuousMode}
                      onChange={(e) => setContinuousMode(e.target.checked)}
                      style={{ accentColor: 'var(--green-primary)' }}
                    />
                    Auto-Continuous
                  </label>
                  <button className="btn btn-secondary btn-sm" onClick={() => navigate('custom')}>
                    <PlusCircle size={14} /> Add Custom Sign
                  </button>
                </div>
              </div>

              <div className="subsection">
                <div className="subsection-title">
                  <span>2. Live Hand Skeleton Overlay</span>
                  <span>State: {cameraState}</span>
                </div>
                <div className={`viewport ${cameraState === 'PREDICTING' ? 'predicting' : ''}`}>
                  {cameraActive && streamRef.current && (
                    <video
                      autoPlay
                      muted
                      playsInline
                      className="mirrored"
                      ref={(el) => {
                        if (el && el.srcObject !== streamRef.current) {
                          el.srcObject = streamRef.current
                        }
                      }}
                    />
                  )}
                  {cameraActive && (
                    <canvas
                      ref={overlayRef}
                      width={640}
                      height={480}
                      className="landmark-overlay"
                    />
                  )}
                  {!cameraActive && annotatedFrame ? (
                    <img src={annotatedFrame} alt="Annotated hand landmark feed" />
                  ) : !cameraActive ? (
                    <div className="viewport-placeholder">
                      <Camera size={40} />
                      <p>Click <strong>Start Camera</strong> to begin live sign recognition.</p>
                    </div>
                  ) : null}
                  <div className="hud-overlay">
                    <span className="hud-pill">{cameraState}</span>
                    <span className="hud-pill">
                      {recording ? `Recording ${Math.round(recordingProgress * 100)}%` : mode}
                    </span>
                  </div>
                  {cameraActive && (
                    <div className="live-caption-bar">
                      <span>
                        {cameraState === 'UNKNOWN'
                          ? 'Not recognised — keep signing'
                          : detectedGesture
                            ? `Detected: ${detectedGesture}`
                            : 'Waiting for sign...'}
                      </span>
                      <span>{Math.round(confidence * 100)}%</span>
                    </div>
                  )}
                </div>

                <div className="btn-row">
                  {!cameraActive ? (
                    <button className="btn btn-primary" onClick={startCamera}>
                      <Camera size={16} /> Start Camera
                    </button>
                  ) : (
                    <button className="btn btn-danger" onClick={stopCamera}>
                      <CameraOff size={16} /> Stop Camera
                    </button>
                  )}
                  {!recording ? (
                    <button className="btn btn-dark-green" onClick={handleStartRecording}>
                      <CircleDot size={16} /> 10s Record
                    </button>
                  ) : (
                    <button className="btn btn-danger" onClick={handleStopRecording}>
                      <Square size={16} /> Stop &amp; Form
                    </button>
                  )}
                  <button className="btn btn-secondary" onClick={handleClear}>
                    <Trash2 size={16} /> Clear
                  </button>
                  <button className="btn btn-secondary" onClick={() => fileInputRef.current?.click()}>
                    <Upload size={16} /> Upload Frame
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    onChange={handleFileUpload}
                    style={{ display: 'none' }}
                  />
                </div>
              </div>
            </section>

            <section className="card">
              <div className="card-header">
                <h2 className="card-title"><Sparkles size={18} /> Recognition &amp; Translation</h2>
                <span className={`badge ${cameraState === 'UNKNOWN' || cameraState === 'ERROR' ? 'err' : 'ok'}`}>
                  {cameraState}
                </span>
              </div>

              <div className="subsection">
                <div className="subsection-title"><span>1. Current Prediction</span></div>
                <div className="gesture-hero">
                  <div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontWeight: 700 }}>
                      DETECTED SIGN
                    </div>
                    <div className="gesture-name">
                      {cameraState === 'UNKNOWN'
                        ? 'Not recognised'
                        : detectedGesture || 'Waiting for a sign...'}
                    </div>
                    <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                      {decisionReason}
                    </div>
                  </div>
                  <div style={{ minWidth: 130 }}>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', textAlign: 'right', fontWeight: 700 }}>
                      {Math.round(confidence * 100)}%
                    </div>
                    <div className="confidence-bar">
                      <div
                        className="confidence-fill"
                        style={{ width: `${Math.round(confidence * 100)}%` }}
                      />
                    </div>
                  </div>
                </div>
              </div>

              <div className="subsection">
                <div className="subsection-title"><span>2. Accepted Word Buffer</span></div>
                <div className="chips">
                  {confirmedGestures.length === 0 ? (
                    <span style={{ color: 'var(--text-muted)', fontSize: '0.86rem' }}>
                      Confirmed signs appear here automatically.
                    </span>
                  ) : (
                    confirmedGestures.map((g, idx) => (
                      <span key={`${g}-${idx}`} className="chip">{g}</span>
                    ))
                  )}
                </div>
              </div>

              <div className="subsection">
                <div className="subsection-title"><span>3. Translated Sentence ({language})</span></div>
                <div className="sentence-box">
                  {sentence || 'Waiting for accepted signs...'}
                </div>
                {translatedText && translatedText !== sentence && (
                  <div className="sentence-box tamil-box">
                    {translatedText}
                  </div>
                )}
                <div className="btn-row">
                  <button
                    className="btn btn-primary"
                    onClick={handleSpeak}
                    disabled={!sentence && !detectedGesture}
                  >
                    <Volume2 size={16} /> Speak ({language})
                  </button>
                </div>
              </div>
            </section>
          </div>
        )}

        {/* ===================== 2. ADD CUSTOM SIGNS ===================== */}
        {activeTab === 'custom' && (
          <div className="grid-equal">
            <section className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <PlusCircle size={18} /> {customForm.key ? `Alter Custom Sign (${customForm.key})` : 'Create New Custom Sign'}
                </h2>
                {customForm.key && (
                  <button
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      setCustomForm(DEFAULT_CUSTOM_FORM)
                      setInfoMsg('')
                    }}
                  >
                    Cancel Alter
                  </button>
                )}
              </div>

              <form onSubmit={handleSaveCustomSign} className="subsection">
                <div className="subsection-title">
                  <span>1. {customForm.key ? 'Alter Sign Details' : 'New Sign Details'}</span>
                  {customForm.key && <span className="custom-tag">Editing Mode</span>}
                </div>
                <div className="form-grid">
                  <div className="field">
                    <label htmlFor="cs-name">English Sign Name *</label>
                    <input
                      id="cs-name"
                      className="input"
                      placeholder="e.g. Good Morning"
                      value={customForm.name}
                      onChange={(e) => setCustomForm({ ...customForm, name: e.target.value })}
                      required
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="cs-tamil">Tamil Translation</label>
                    <input
                      id="cs-tamil"
                      className="input"
                      placeholder="e.g. காலை வணக்கம்"
                      value={customForm.tamil}
                      onChange={(e) => setCustomForm({ ...customForm, tamil: e.target.value })}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="cs-cat">Category</label>
                    <select
                      id="cs-cat"
                      className="select-pill"
                      value={customForm.category}
                      onChange={(e) => setCustomForm({ ...customForm, category: e.target.value })}
                    >
                      <option value="Custom">Custom</option>
                      <option value="Greeting">Greeting</option>
                      <option value="Needs">Needs</option>
                      <option value="Emergency">Emergency</option>
                      <option value="Action">Action</option>
                      <option value="Response">Response</option>
                    </select>
                  </div>
                  <div className="field">
                    <label htmlFor="cs-emoji">Emoji Icon</label>
                    <input
                      id="cs-emoji"
                      className="input"
                      placeholder="🤟"
                      value={customForm.emoji}
                      onChange={(e) => setCustomForm({ ...customForm, emoji: e.target.value })}
                    />
                  </div>
                  <div className="field full">
                    <label htmlFor="cs-desc">How to Perform the Sign</label>
                    <textarea
                      id="cs-desc"
                      className="textarea"
                      placeholder="Describe hand shape, palm direction, and motion..."
                      value={customForm.description}
                      onChange={(e) => setCustomForm({ ...customForm, description: e.target.value })}
                    />
                  </div>
                </div>
                <div className="btn-row">
                  <button type="submit" className="btn btn-primary" disabled={savingSign}>
                    <CheckCircle2 size={16} />
                    {savingSign
                      ? 'Saving...'
                      : customForm.key
                        ? 'Save Changes (Alter)'
                        : 'Save New Sign'}
                  </button>
                  {customForm.key && (
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={() => setCustomForm(DEFAULT_CUSTOM_FORM)}
                    >
                      Cancel
                    </button>
                  )}
                </div>
              </form>

              <div className="subsection">
                <div className="subsection-title">
                  <span>2. Capture &amp; Manage Hand Samples</span>
                  <span>{cameraActive ? 'Camera On' : 'Camera Off'}</span>
                </div>
                <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginBottom: 10 }}>
                  Record 3–5 clear samples per sign. Use Undo or Clear Samples to re-record a cleaner pose.
                </p>
                <div className="controls-row" style={{ marginBottom: 10 }}>
                  <select
                    className="select-pill"
                    value={selectedCustomKey}
                    onChange={(e) => setSelectedCustomKey(e.target.value)}
                    disabled={customSigns.length === 0}
                  >
                    {customSigns.length === 0 ? (
                      <option value="">Save a sign first</option>
                    ) : (
                      customSigns.map((s) => (
                        <option key={s.key} value={s.key}>
                          {s.emoji} {s.name} ({s.sample_count}/25 samples)
                        </option>
                      ))
                    )}
                  </select>
                  {!cameraActive ? (
                    <button className="btn btn-secondary btn-sm" onClick={startCamera}>
                      <Camera size={15} /> Start Camera
                    </button>
                  ) : (
                    <button className="btn btn-danger btn-sm" onClick={stopCamera}>
                      <CameraOff size={15} /> Stop
                    </button>
                  )}
                </div>

                {cameraActive && streamRef.current && (
                  <div className="viewport compact" style={{ marginBottom: 10 }}>
                    <video
                      autoPlay
                      muted
                      playsInline
                      className="mirrored"
                      ref={(el) => {
                        if (el && el.srcObject !== streamRef.current) {
                          el.srcObject = streamRef.current
                        }
                      }}
                    />
                  </div>
                )}

                <div className="btn-row">
                  <button
                    className="btn btn-primary btn-sm"
                    onClick={() => handleCaptureSamples(1)}
                    disabled={!selectedCustomKey || !cameraActive || capturingSample}
                  >
                    <CircleDot size={15} /> Save 1 Sample
                  </button>
                  <button
                    className="btn btn-dark-green btn-sm"
                    onClick={() => handleCaptureSamples(5)}
                    disabled={!selectedCustomKey || !cameraActive || capturingSample}
                  >
                    <CircleDot size={15} />
                    {capturingSample ? 'Capturing...' : 'Auto-Capture 5'}
                  </button>
                  <button
                    className="btn btn-secondary btn-sm"
                    onClick={handleUndoLastSample}
                    disabled={!selectedCustomKey || capturingSample}
                  >
                    Undo Last
                  </button>
                  <button
                    className="btn btn-danger btn-sm"
                    onClick={handleClearSamples}
                    disabled={!selectedCustomKey || capturingSample}
                  >
                    Clear Samples
                  </button>
                </div>
              </div>
            </section>

            <section className="card">
              <div className="card-header">
                <h2 className="card-title"><Hand size={18} /> Manage Saved Signs</h2>
                <span className="badge ok">{customSigns.length} saved</span>
              </div>

              <div className="subsection">
                <div className="controls-row">
                  <input
                    type="search"
                    className="input"
                    style={{ flex: 1 }}
                    placeholder="Search saved signs or Tamil..."
                    value={customSearch}
                    onChange={(e) => setCustomSearch(e.target.value)}
                  />
                </div>
              </div>

              {customSigns.length === 0 ? (
                <div className="empty-state">
                  No custom signs added yet. Create your first sign on the left, save hand samples, and manage them here!
                </div>
              ) : (
                <div className="guide-grid">
                  {customSigns
                    .filter((s) => {
                      const q = customSearch.trim().toLowerCase()
                      if (!q) return true
                      return (
                        s.name.toLowerCase().includes(q) ||
                        s.key.toLowerCase().includes(q) ||
                        (s.tamil || '').toLowerCase().includes(q)
                      )
                    })
                    .map((s) => {
                      const isActive = s.enabled !== false
                      const isSelected = selectedCustomKey === s.key
                      return (
                        <div
                          key={s.key}
                          className="guide-card"
                          style={{
                            borderColor: isSelected ? 'var(--green-primary)' : undefined,
                            opacity: isActive ? 1 : 0.65,
                          }}
                        >
                          <div className="guide-card-top">
                            <h4>{s.emoji} {s.name}</h4>
                            <span className="custom-tag">{s.sample_count} samples</span>
                          </div>
                          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                            <span className="badge" style={{ padding: '2px 8px', fontSize: '0.7rem' }}>
                              {s.key}
                            </span>
                            <button
                              type="button"
                              className={`badge ${isActive ? 'ok' : 'warn'}`}
                              style={{ padding: '2px 8px', fontSize: '0.7rem', cursor: 'pointer' }}
                              onClick={() => handleToggleCustomSign(s)}
                              title="Click to enable or disable in Live Studio"
                            >
                              {isActive ? 'Active' : 'Disabled'}
                            </button>
                          </div>
                          {s.tamil && (
                            <p style={{ color: 'var(--green-dark)', fontWeight: 700 }}>{s.tamil}</p>
                          )}
                          <p>{s.description}</p>
                          <div className="btn-row" style={{ marginTop: 8 }}>
                            <button
                              className="btn btn-secondary btn-sm"
                              onClick={() => handleEditCustomSign(s)}
                            >
                              Alter
                            </button>
                            <button
                              className={`btn btn-sm ${isSelected ? 'btn-dark-green' : 'btn-primary'}`}
                              onClick={() => setSelectedCustomKey(s.key)}
                            >
                              {isSelected ? 'Selected' : 'Samples'}
                            </button>
                            <button
                              className="btn btn-danger btn-sm"
                              onClick={() => handleDeleteCustomSign(s.key)}
                              title="Delete custom sign"
                            >
                              <Trash2 size={14} />
                            </button>
                          </div>
                        </div>
                      )
                    })}
                </div>
              )}
            </section>
          </div>
        )}

        {/* ===================== 3. GESTURE GUIDE ===================== */}
        {activeTab === 'guide' && (
          <section className="card">
            <div className="card-header">
              <h2 className="card-title"><BookOpen size={18} /> Supported ISL Gestures</h2>
              <div className="controls-row">
                <select
                  className="select-pill"
                  value={guideMode}
                  onChange={(e) => setGuideMode(e.target.value)}
                >
                  <option value="sentence">Sentence Mode</option>
                  <option value="alphabet">Alphabet Mode</option>
                  <option value="numbers">Numbers Mode</option>
                </select>
                <input
                  type="search"
                  placeholder="Search signs or Tamil..."
                  className="input"
                  value={guideSearch}
                  onChange={(e) => setGuideSearch(e.target.value)}
                />
                <label className="badge ok" style={{ cursor: 'pointer', minHeight: 40 }}>
                  <input
                    type="checkbox"
                    checked={customOnlyFilter}
                    onChange={(e) => setCustomOnlyFilter(e.target.checked)}
                    style={{ accentColor: 'var(--green-primary)' }}
                  />
                  Custom Only
                </label>
              </div>
            </div>

            {guideEntries.length === 0 ? (
              <div className="empty-state">No gestures match your filter.</div>
            ) : (
              <div className="guide-grid">
                {guideEntries.map(([key, item]) => (
                  <div key={key} className="guide-card">
                    <div className="guide-card-top">
                      <h4>{item.emoji || '🤟'} {item.name}</h4>
                      {item.is_custom && <span className="custom-tag">Custom</span>}
                    </div>
                    {item.tamil && (
                      <p style={{ color: 'var(--green-dark)', fontWeight: 700 }}>{item.tamil}</p>
                    )}
                    <p>{item.description}</p>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {/* ===================== 4. DATASET & TRAINING ===================== */}
        {activeTab === 'dataset' && (
          <div className="grid-equal">
            <section className="card">
              <div className="card-header">
                <h2 className="card-title"><Database size={18} /> Collect Real Signer Clips</h2>
                <span className={`badge ${cameraActive ? 'ok' : 'warn'}`}>
                  {cameraActive ? 'Camera Ready' : 'Camera Off'}
                </span>
              </div>

              <div className="subsection">
                <div className="subsection-title"><span>1. Clip Metadata</span></div>
                <div className="form-grid">
                  <div className="field">
                    <label>Sign Class</label>
                    <select
                      className="select-pill"
                      value={trainClass}
                      onChange={(e) => setTrainClass(e.target.value)}
                    >
                      {(sentenceClasses.length ? sentenceClasses : ['GOOD', 'HELLO', 'YES', 'NO', 'THANK_YOU', 'HELP']).map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>
                  </div>
                  <div className="field">
                    <label>Signer ID</label>
                    <input
                      type="text"
                      className="input"
                      value={trainSigner}
                      onChange={(e) => setTrainSigner(e.target.value)}
                      placeholder="e.g. signer_real_01"
                    />
                  </div>
                </div>
                <div className="btn-row">
                  <button
                    className="btn btn-primary"
                    onClick={handleCollectRealClip}
                    disabled={!cameraActive || collectingClip}
                  >
                    <CircleDot size={16} />
                    {collectingClip ? 'Recording 2s Clip...' : 'Record 2s Real Clip'}
                  </button>
                  {!cameraActive && (
                    <button className="btn btn-secondary" onClick={startCamera}>
                      <Camera size={16} /> Start Camera
                    </button>
                  )}
                </div>
              </div>

              <div className="subsection">
                <div className="subsection-title"><span>2. Real Dataset Summary</span></div>
                <div className="controls-row" style={{ marginBottom: 10 }}>
                  <span className="badge ok">Real Clips: {datasetStatus.total_real_clips}</span>
                  <span className="badge">Signers: {datasetStatus.total_signers}</span>
                </div>
                <div className="chips">
                  {Object.keys(datasetStatus.classes || {}).length === 0 ? (
                    <span style={{ color: 'var(--text-muted)', fontSize: '0.86rem' }}>
                      No custom video clips recorded yet. Kaggle ISL datasets are already trained and active.
                    </span>
                  ) : (
                    Object.entries(datasetStatus.classes).map(([cls, cnt]) => (
                      <span key={cls} className="chip">{cls}: {cnt}</span>
                    ))
                  )}
                </div>
              </div>
            </section>

            <section className="card">
              <div className="card-header">
                <h2 className="card-title"><Cpu size={18} /> Train &amp; Quantize Pipeline</h2>
              </div>
              <div className="subsection">
                <div className="subsection-title"><span>1. Automated Training</span></div>
                <p style={{ fontSize: '0.88rem', color: 'var(--text-secondary)', marginBottom: 12 }}>
                  Runs <code>real_dataset_pipeline.py</code>, trains <strong>MLP Baseline</strong>, <strong>CNN-GRU</strong>, and <strong>SPOTER Transformer</strong>, exports FP32 &amp; INT8 ONNX models, and updates evaluation metrics.
                </p>
                <button
                  className="btn btn-dark-green"
                  onClick={handleRunTraining}
                  disabled={trainingBusy}
                >
                  <Play size={16} />
                  {trainingBusy ? 'Training in Progress...' : 'Train All Models & Evaluate'}
                </button>
              </div>
            </section>
          </div>
        )}

        {/* ===================== 5. EVALUATION & LOGS ===================== */}
        {activeTab === 'logs' && (
          <div style={{ display: 'grid', gap: 20 }}>
            {evalReport && (
              <section className="card">
                <div className="card-header">
                  <h2 className="card-title"><Cpu size={18} /> Model Evaluation Report ({evalReport.dataset_type})</h2>
                  <span className="badge ok">
                    Test Clips: {evalReport.test_clips} | Classes: {evalReport.num_classes}
                  </span>
                </div>
                <div className="kpi-grid">
                  <div className="kpi-card">
                    <div className="kpi-label">Best Top-1 Accuracy</div>
                    <div className="kpi-value">
                      {(Math.max(...Object.values(evalReport.models || {}).filter(Boolean).map((m) => m.top1_accuracy)) * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">SPOTER Macro-F1</div>
                    <div className="kpi-value">
                      {evalReport.models?.spoter_transformer ? (evalReport.models.spoter_transformer.macro_f1 * 100).toFixed(1) + '%' : '—'}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">CNN-GRU Latency</div>
                    <div className="kpi-value">
                      {evalReport.models?.cnn_gru_fp32 ? `${evalReport.models.cnn_gru_fp32.inference_ms} ms` : '—'}
                    </div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Test Classes</div>
                    <div className="kpi-value">{evalReport.num_classes}</div>
                  </div>
                </div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Top-1 Accuracy</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>Macro-F1</th>
                        <th>Latency (ms)</th>
                        <th>FPS</th>
                        <th>Size (MB)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(evalReport.models || {}).map(([name, m]) =>
                        m ? (
                          <tr key={name}>
                            <td><strong>{name}</strong></td>
                            <td>{(m.top1_accuracy * 100).toFixed(1)}%</td>
                            <td>{(m.precision_macro * 100).toFixed(1)}%</td>
                            <td>{(m.recall_macro * 100).toFixed(1)}%</td>
                            <td>{(m.macro_f1 * 100).toFixed(1)}%</td>
                            <td>{m.inference_ms}</td>
                            <td>{m.fps}</td>
                            <td>{m.model_size_mb}</td>
                          </tr>
                        ) : null
                      )}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            <section className="card">
              <div className="card-header">
                <h2 className="card-title"><Activity size={18} /> Session History</h2>
                <button className="btn btn-secondary btn-sm" onClick={loadLogsAndCompliance}>
                  <RefreshCw size={14} /> Refresh
                </button>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Timestamp</th>
                      <th>Mode</th>
                      <th>Language</th>
                      <th>Gestures</th>
                      <th>Output</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(logsData.entries || []).length === 0 ? (
                      <tr>
                        <td colSpan={5} style={{ color: 'var(--text-muted)' }}>
                          No session entries recorded yet.
                        </td>
                      </tr>
                    ) : (
                      logsData.entries.map((row, idx) => (
                        <tr key={idx}>
                          <td>{row.timestamp}</td>
                          <td>{row.mode}</td>
                          <td>{row.language}</td>
                          <td>{row.gestures}</td>
                          <td>{row.output}</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}

        {/* ===================== 6. SETTINGS & SYSTEM STATUS ===================== */}
        {activeTab === 'settings' && (
          <div className="grid-equal">
            <section className="card">
              <div className="card-header">
                <h2 className="card-title"><ShieldCheck size={18} /> System Connections &amp; Status</h2>
                <button className="btn btn-secondary btn-sm" onClick={() => { fetchAllMeta(); loadLogsAndCompliance(); }}>
                  <RefreshCw size={14} /> Refresh Status
                </button>
              </div>

              <div className="subsection">
                <div className="subsection-title"><span>1. Core Services</span></div>
                <div className="status-list">
                  <div className="status-row">
                    <div>
                      <div className="status-row-label">Backend API</div>
                      <div className="status-row-sub">Flask REST service (port 5000)</div>
                    </div>
                    <span className={`badge ${health.status === 'ok' ? 'ok' : 'err'}`}>
                      <span className="dot" />
                      {health.status === 'ok' ? 'Connected' : health.status}
                    </span>
                  </div>

                  <div className="status-row">
                    <div>
                      <div className="status-row-label">Active AI Model</div>
                      <div className="status-row-sub">MediaPipe + deep learning inference pipeline</div>
                    </div>
                    <span className="badge ok">
                      <Cpu size={14} /> {health.model_type}
                    </span>
                  </div>

                  <div className="status-row">
                    <div>
                      <div className="status-row-label">Redis Cache &amp; Telemetry</div>
                      <div className="status-row-sub">Config, Tamil translation cache &amp; frame buffer</div>
                    </div>
                    <span className={`badge ${health.redis_connected ? 'ok' : 'warn'}`}>
                      <Database size={14} /> {health.redis_connected ? 'Connected' : health.redis_backend || 'Fallback'}
                    </span>
                  </div>

                  <div className="status-row">
                    <div>
                      <div className="status-row-label">BIS Compliance</div>
                      <div className="status-row-sub">IS 13252 / IS 16333 safety &amp; audit monitoring</div>
                    </div>
                    <span className={`badge ${health.bis_compliance ? 'ok' : 'warn'}`}>
                      <ShieldCheck size={14} /> {health.bis_compliance ? 'Enabled' : 'Unavailable'}
                    </span>
                  </div>
                </div>
              </div>

              {complianceData?.available && (
                <div className="subsection">
                  <div className="subsection-title"><span>2. Safety Audit Summary</span></div>
                  <div className="controls-row">
                    <span className="badge ok">
                      State: {complianceData.health?.system_state || 'healthy'}
                    </span>
                    <span className="badge">
                      Total Errors: {complianceData.health?.total_errors ?? 0}
                    </span>
                    <span className="badge">
                      Sessions Logged: {logsData.stats?.total_entries ?? 0}
                    </span>
                  </div>
                </div>
              )}
            </section>

            <section className="card">
              <div className="card-header">
                <h2 className="card-title"><SettingsIcon size={18} /> Preferences &amp; Diagnostics</h2>
              </div>

              <div className="subsection">
                <div className="subsection-title"><span>1. Recognition Engine Preferences</span></div>
                <div className="form-grid">
                  <div className="field">
                    <label htmlFor="pref-engine">AI Engine Mode</label>
                    <select
                      id="pref-engine"
                      className="select-pill"
                      value={engineMode}
                      onChange={(e) => setEngineMode(e.target.value)}
                    >
                      <option value="auto">Auto (Best Accuracy)</option>
                      <option value="cnn_gru">Pure CNN-GRU</option>
                      <option value="geometric">Geometric 21-Landmark</option>
                      <option value="custom">Custom Signs Only</option>
                    </select>
                  </div>
                  <div className="field">
                    <label htmlFor="pref-lang">Default Output Language</label>
                    <select
                      id="pref-lang"
                      className="select-pill"
                      value={language}
                      onChange={(e) => setLanguage(e.target.value)}
                    >
                      {configData.languages.map((lang) => (
                        <option key={lang} value={lang}>{lang}</option>
                      ))}
                    </select>
                  </div>
                  <div className="field full">
                    <label className="status-row" style={{ cursor: 'pointer' }}>
                      <div>
                        <div className="status-row-label">Auto-Continuous Sentence Mode</div>
                        <div className="status-row-sub">
                          Appends confirmed signs automatically and speaks after a brief pause.
                        </div>
                      </div>
                      <input
                        type="checkbox"
                        checked={continuousMode}
                        onChange={(e) => setContinuousMode(e.target.checked)}
                        style={{ width: 18, height: 18, accentColor: 'var(--green-primary)' }}
                      />
                    </label>
                  </div>
                </div>
              </div>

              <div className="subsection">
                <div className="subsection-title"><span>2. Live Developer Diagnostics</span></div>
                <div className="kpi-grid" style={{ marginBottom: 0 }}>
                  <div className="kpi-card">
                    <div className="kpi-label">FPS</div>
                    <div className="kpi-value">{diagMetrics.fps}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Inference Latency</div>
                    <div className="kpi-value">{diagMetrics.inference_ms} ms</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Buffer Length</div>
                    <div className="kpi-value">{diagMetrics.buffer_length}/30</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Cache Hits</div>
                    <div className="kpi-value">
                      {diagMetrics.redis_telemetry?.cache_hits ?? health.redis_telemetry?.cache_hits ?? 0}
                    </div>
                  </div>
                </div>
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  )
}
