import { useState } from 'react';
import { Layers, Plus } from 'lucide-react';
import UploadView from './components/UploadView';
import DashboardView from './components/DashboardView';
import './index.css';

function App() {
  const [projectId, setProjectId] = useState(null);
  const [view, setView] = useState('upload');

  const startNewProject = () => {
    setProjectId(null);
    setView('upload');
  };

  return (
    <div className="dashboard-app">
      <header className="app-header">
        <div className="app-brand"><Layers size={24} /><span>NIRMAN<span>XR</span></span></div>
        {view === 'dashboard' && <button className="new-project-button" onClick={startNewProject}><Plus size={17} />New project</button>}
      </header>
      <main className="dashboard-main">
        {view === 'upload' ? (
          <UploadView onComplete={(id) => { setProjectId(id); setView('dashboard'); }} />
        ) : (
          <DashboardView projectId={projectId} onNewProject={startNewProject} />
        )}
      </main>
    </div>
  );
}

export default App;
