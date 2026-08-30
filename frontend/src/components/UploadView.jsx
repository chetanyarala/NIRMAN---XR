import React, { useState, useEffect } from 'react';
import { UploadCloud, CheckCircle, Activity, Loader2, X } from 'lucide-react';

const API_BASE = 'http://localhost:8000';

function UploadView({ onComplete }) {
  const [projectId, setProjectId] = useState(`proj_${Date.now()}`);
  const [files, setFiles] = useState([]);
  const [status, setStatus] = useState('idle'); // 'idle', 'uploading', 'processing', 'completed', 'failed'
  const [pipelineState, setPipelineState] = useState(null);
  const [errorMsg, setErrorMsg] = useState('');

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      // Append the new files to the existing files instead of overwriting
      setFiles(prev => [...prev, ...Array.from(e.target.files)]);
    }
  };

  const removeFile = (indexToRemove) => {
    setFiles(prev => prev.filter((_, index) => index !== indexToRemove));
  };

  const handleUpload = async () => {
    if (files.length === 0) {
      setErrorMsg('Please select files to upload.');
      return;
    }
    
    setStatus('uploading');
    setErrorMsg('');
    
    try {
      // 1. Upload File
      const formData = new FormData();
      files.forEach(file => {
        formData.append('files', file);
      });
      
      const uploadRes = await fetch(`${API_BASE}/projects/${projectId}/upload`, {
        method: 'POST',
        body: formData,
      });
      
      if (!uploadRes.ok) throw new Error('Upload failed');
      
      // 2. Start Process
      setStatus('processing');
      const processRes = await fetch(`${API_BASE}/projects/${projectId}/process`, {
        method: 'POST',
      });
      
      if (!processRes.ok) throw new Error('Failed to start pipeline');
      
    } catch (err) {
      console.error(err);
      setStatus('failed');
      setErrorMsg(err.message);
    }
  };

  // Poll status while processing
  useEffect(() => {
    let interval;
    if (status === 'processing') {
      interval = setInterval(async () => {
        try {
          const res = await fetch(`${API_BASE}/projects/${projectId}/status`);
          if (!res.ok) throw new Error('Unable to read processing status');
          const data = await res.json();
          setPipelineState(data);
          
          if (data.status === 'completed') {
            setStatus('completed');
            clearInterval(interval);
            setTimeout(() => {
              onComplete(projectId);
            }, 1500);
          } else if (data.status === 'failed') {
            setStatus('failed');
            setErrorMsg(data.message || 'Pipeline processing failed');
            clearInterval(interval);
          }
        } catch (err) {
          console.error("Error polling status:", err);
        }
      }, 2000);
    }
    return () => clearInterval(interval);
  }, [status, projectId, onComplete]);

  return (
    <div className="glass-card" style={{ maxWidth: '600px', margin: '0 auto', textAlign: 'center' }}>
      <h2 className="text-2xl text-gradient mb-4">Start New Analysis</h2>
      <p className="text-muted mb-8">Upload IFC, site images, and a JSON/CSV/XLSX schedule. Progress is shown only when actual-progress evidence is supplied.</p>

      {status === 'idle' && (
        <div className="flex flex-col items-center gap-4">
          <div 
            style={{ 
              border: '2px dashed var(--border-color)', 
              borderRadius: '12px',
              padding: '3rem',
              width: '100%',
              cursor: 'pointer',
              background: 'rgba(255, 255, 255, 0.02)'
            }}
            onClick={() => document.getElementById('file-upload').click()}
          >
            <UploadCloud size={48} className="text-muted mb-4 mx-auto" />
            <p>Drag & Drop or Click to Upload</p>
            <input 
              id="file-upload" 
              type="file" 
              multiple
              accept=".ifc,.jpg,.jpeg,.png,.json,.csv,.xlsx,.xls"
              style={{ display: 'none' }} 
              onChange={handleFileChange} 
            />
          </div>
          
          {files.length > 0 && (
            <div className="w-full mt-4 text-left">
              <h4 className="text-sm uppercase text-muted mb-2">Selected Files</h4>
              <ul className="flex flex-col gap-2">
                {files.map((file, index) => (
                  <li key={index} className="flex justify-between items-center bg-[rgba(255,255,255,0.05)] px-3 py-2 rounded-lg border border-[rgba(255,255,255,0.1)] text-sm">
                    <span className="truncate pr-4" style={{ maxWidth: '90%' }}>{file.name}</span>
                    <button 
                      onClick={() => removeFile(index)} 
                      className="text-muted hover:text-accent-red transition-colors"
                      title="Remove file"
                    >
                      <X size={16} />
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
          
          {errorMsg && <p className="text-accent-red mt-2">{errorMsg}</p>}
          
          <button 
            className="btn btn-primary w-full mt-4" 
            onClick={handleUpload}
            disabled={files.length === 0}
          >
            Start Pipeline
          </button>
        </div>
      )}

      {(status === 'uploading' || status === 'processing') && (
        <div className="flex flex-col items-center p-6">
          <Loader2 size={48} className="text-accent-blue animate-pulse mb-6" style={{ animationDuration: '3s' }} />
          <h3 className="text-xl mb-2">
            {status === 'uploading' ? 'Uploading Files...' : 'AI Pipeline Running'}
          </h3>
          
          {pipelineState && pipelineState.status === 'processing' && (
            <div className="w-full mt-6 text-left">
              <div className="flex justify-between mb-2 text-sm text-muted">
                <span>{pipelineState.message || pipelineState.stage}</span>
                <span>{pipelineState.progress}%</span>
              </div>
              <div className="progress-bg">
                <div 
                  className="progress-fill" 
                  style={{ width: `${pipelineState.progress}%` }}
                ></div>
              </div>
            </div>
          )}
        </div>
      )}

      {status === 'completed' && (
        <div className="flex flex-col items-center p-6">
          <CheckCircle size={64} className="text-accent-green mb-4" />
          <h3 className="text-2xl mb-2">Processing Complete</h3>
          <p className="text-muted">Loading dashboard...</p>
        </div>
      )}

      {status === 'failed' && (
        <div className="flex flex-col items-center p-6">
          <Activity size={64} className="text-accent-red mb-4" />
          <h3 className="text-2xl mb-2">Processing Failed</h3>
          <p className="text-accent-red mb-6">{errorMsg}</p>
          <button className="btn btn-secondary" onClick={() => setStatus('idle')}>
            Try Again
          </button>
        </div>
      )}
    </div>
  );
}

export default UploadView;
