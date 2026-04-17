import { useState } from 'react'
import './index.css'

function App() {
    const [file, setFile] = useState<File | null>(null)
    const [style, setStyle] = useState('picasso')
    const [previewUrl, setPreviewUrl] = useState<string | null>(null)
    const [resultUrl, setResultUrl] = useState<string | null>(null)
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState<string | null>(null)

    const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
        const selected = event.target.files?.[0] ?? null
        setFile(selected)
        setResultUrl(null)
        setError(null)

        if (selected) {
            setPreviewUrl(URL.createObjectURL(selected))
        }
    }

    const handleSubmit = async (event: React.FormEvent) => {
        event.preventDefault()
        if (!file) return

        setLoading(true)
        setError(null)
        setResultUrl(null)

        const formData = new FormData()
        formData.append('file', file)
        formData.append('style', style)

        try {
            const response = await fetch('/api/stylize', {
                method: 'POST',
                body: formData,
            })

            if (!response.ok) {
                throw new Error('Upload failed')
            }

            const data = await response.json()
            setResultUrl(data.url)
        } catch (err) {
            setError((err as Error).message)
        } finally {
            setLoading(false)
        }
    }

    return (
        <div className="app-shell">
            <div className="card">
                <h1>Tool vẽ lại ảnh</h1>
                <p>Upload ảnh và nhận lại bản vẽ theo phong cách demo.</p>

                <form onSubmit={handleSubmit} className="upload-form">
                    <input type="file" accept="image/*" onChange={handleFileChange} />
                    <select value={style} onChange={(event) => setStyle(event.target.value)}>
                        <option value="picasso">Picasso</option>
                        <option value="default">Default</option>
                    </select>
                    <button type="submit" disabled={!file || loading}>
                        {loading ? 'Đang xử lý...' : 'Vẽ lại ảnh'}
                    </button>
                </form>

                {previewUrl && (
                    <div className="preview-block">
                        <h2>Ảnh gốc</h2>
                        <img src={previewUrl} alt="Preview" className="preview-image" />
                    </div>
                )}

                {resultUrl && (
                    <div className="preview-block">
                        <h2>Ảnh đã vẽ lại</h2>
                        <img src={resultUrl} alt="Result" className="preview-image" />
                    </div>
                )}

                {error && <p className="error-text">Lỗi: {error}</p>}
            </div>
        </div>
    )
}

export default App
