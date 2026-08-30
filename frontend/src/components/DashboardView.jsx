import React, { useState, useEffect } from 'react';
import { 
  Activity, AlertTriangle, Calendar, CheckCircle, 
  Clock, HardHat, TrendingUp, AlertOctagon, Info 
} from 'lucide-react';
import { 
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  PieChart, Pie, Cell, LineChart, Line
} from 'recharts';

const API_BASE = 'http://localhost:8000';

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6'];

function DashboardView({ projectId }) {
  const [projectData, setProjectData] = useState(null);
  const [disciplines, setDisciplines] = useState(null);
  const [schedule, setSchedule] = useState(null);
  const [recovery, setRecovery] = useState(null);
  const [resources, setResources] = useState(null);
  const [decision, setDecision] = useState(null);
  const [bottleneck, setBottleneck] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    const fetchAllData = async () => {
      try {
        setLoading(true);
        const projectQuery = projectId ? `?projectId=${encodeURIComponent(projectId)}` : '';
        const [projRes, discRes, schedRes, recovRes, resRes, decRes, botRes] = await Promise.all([
          fetch(`${API_BASE}/project${projectQuery}`),
          fetch(`${API_BASE}/disciplines${projectQuery}`),
          fetch(`${API_BASE}/schedule${projectQuery}`),
          fetch(`${API_BASE}/recovery${projectQuery}`),
          fetch(`${API_BASE}/resources${projectQuery}`),
          fetch(`${API_BASE}/decision${projectQuery}`),
          fetch(`${API_BASE}/bottleneck${projectQuery}`),
        ]);

        if (!projRes.ok) throw new Error("Failed to load project data");

        setProjectData(await projRes.json());
        setDisciplines(await discRes.json());
        setSchedule(await schedRes.json());
        setRecovery(await recovRes.json());
        setResources(await resRes.json());
        setDecision(await decRes.json());
        setBottleneck(await botRes.json());
        setLoading(false);
      } catch (err) {
        console.error(err);
        setError("Error loading dashboard data. The pipeline might not have generated all reports yet.");
        setLoading(false);
      }
    };
    fetchAllData();
  }, [projectId]);

  if (loading) {
    return (
      <div className="flex justify-center items-center h-64">
        <Activity size={48} className="text-accent-blue animate-pulse" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="glass-card text-center p-8">
        <AlertTriangle size={48} className="text-accent-red mx-auto mb-4" />
        <h3 className="text-xl mb-2 text-accent-red">Data Loading Error</h3>
        <p className="text-muted">{error}</p>
      </div>
    );
  }

  // Formatting for Recharts
  const disciplineChartData = disciplines?.disciplines ? 
    Object.entries(disciplines.disciplines).filter(([, valObj]) => valObj?.completion_percent !== null && valObj?.completion_percent !== undefined).map(([name, valObj]) => ({ 
      name, 
      value: valObj.completion_percent 
    })) : [];

  const scheduleTasksData = schedule?.tasks ? 
    schedule.tasks.filter(t => t.actual_progress !== null && t.actual_progress !== undefined && t.expected_progress !== null && t.expected_progress !== undefined).slice(0, 5).map(t => ({
      name: t.task_id,
      planned: t.expected_progress !== undefined ? t.expected_progress : 100,
      actual: t.actual_progress !== undefined && t.actual_progress !== null ? t.actual_progress : 0,
    })) : [];
  const hasProgress = projectData?.project_progress !== null && projectData?.project_progress !== undefined;
  const evidence = projectData?.upload_manifest?.evidence;

  return (
    <div className="dashboard-layout">
      <div className="dashboard-intro">
        <div><p className="eyebrow">Project command center</p><h2>Construction intelligence</h2><p>{projectData?.upload_manifest?.file_count ? `${projectData.upload_manifest.file_count} uploaded file${projectData.upload_manifest.file_count === 1 ? '' : 's'} powering this project view.` : 'Live progress, risks, and recovery signals in one view.'}</p></div>
        <div className="dashboard-date"><Calendar size={16} /> {projectData?.reference_date || 'Latest project snapshot'}</div>
      </div>
      {evidence?.status === 'INSUFFICIENT_EVIDENCE' && (
        <div className="glass-card" style={{ borderColor: 'rgba(245,158,11,0.55)' }}>
          <div className="flex items-start gap-3">
            <AlertTriangle className="text-accent-orange shrink-0" size={22} />
            <div><h3 className="text-lg mb-1">Insufficient evidence for calculated progress</h3><p className="text-sm text-muted">{evidence.missing_for_progress?.join('; ') || 'Upload matching BIM, site evidence, and schedule data.'}</p></div>
          </div>
        </div>
      )}
      {/* Overview Stats */}
      <div className="grid-cols-4">
        <div className="glass-card">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-muted text-sm uppercase">Project Health</h3>
            <Activity className={(projectData?.project_health?.status || projectData?.project_health) === 'HEALTHY' ? 'text-accent-green' : 'text-accent-red'} size={20} />
          </div>
          <p className="text-2xl font-bold">{projectData?.project_health?.status || projectData?.project_health || 'UNKNOWN'}</p>
          <div className="mt-4 flex gap-2">
            <span className={`badge ${(projectData?.project_health?.status || projectData?.project_health) === 'HEALTHY' ? 'badge-green' : 'badge-red'}`}>
              {(projectData?.evidence_coverage || projectData?.project_health?.evidence_coverage || 0) > 0.5 ? 'Good Coverage' : 'Low Evidence'}
            </span>
          </div>
        </div>

        <div className="glass-card">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-muted text-sm uppercase">Overall Progress</h3>
            <TrendingUp className="text-accent-blue" size={20} />
          </div>
          <p className="text-2xl font-bold">{hasProgress ? `${projectData.project_progress.toFixed(1)}%` : 'Unavailable'}</p>
          <div className="progress-bg mt-4">
            <div className="progress-fill" style={{ width: `${hasProgress ? projectData.project_progress : 0}%` }}></div>
          </div>
        </div>

        <div className="glass-card">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-muted text-sm uppercase">AI Confidence</h3>
            <CheckCircle className="text-accent-purple" size={20} />
          </div>
          <p className="text-2xl font-bold">{hasProgress ? `${((projectData?.progress_confidence || 0) * 100).toFixed(1)}%` : 'Unavailable'}</p>
          <p className="text-sm text-muted mt-2">{hasProgress ? 'Based on reported evidence' : 'No progress inference was made'}</p>
        </div>

        <div className="glass-card">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-muted text-sm uppercase">Primary Bottleneck</h3>
            <AlertOctagon className="text-accent-orange" size={20} />
          </div>
          <p className="text-xl font-bold truncate" title={bottleneck?.primary_bottleneck?.task_name}>
            {bottleneck?.primary_bottleneck?.task_name || 'None'}
          </p>
          <p className="text-sm text-accent-red mt-2">
            {bottleneck?.primary_bottleneck?.schedule_deviation !== null && bottleneck?.primary_bottleneck?.schedule_deviation !== undefined ? `${bottleneck.primary_bottleneck.schedule_deviation}% deviation` : 'Unavailable'}
          </p>
        </div>
      </div>

      <div className="grid-cols-2">
        {/* Disciplines Chart */}
        <div className="glass-card">
          <h3 className="text-xl mb-6">Discipline Progress</h3>
          {disciplineChartData.some(item => item.value !== null && item.value !== undefined) ? <div style={{ width: '100%', height: 300 }}>
            <ResponsiveContainer>
              <BarChart data={disciplineChartData} layout="vertical" margin={{ left: 40 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" horizontal={false} />
                <XAxis type="number" domain={[0, 100]} stroke="#94a3b8" />
                <YAxis dataKey="name" type="category" stroke="#94a3b8" width={80} />
                <Tooltip cursor={{fill: 'rgba(255,255,255,0.05)'}} contentStyle={{ backgroundColor: 'var(--bg-dark)', borderColor: 'var(--border-color)', borderRadius: '8px' }} />
                <Bar dataKey="value" fill="var(--accent-blue)" radius={[0, 4, 4, 0]}>
                  {disciplineChartData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div> : <p className="text-muted">No per-discipline progress was provided. BIM-only disciplines are retained as baseline evidence.</p>}
        </div>

        {/* Schedule Deviations */}
        <div className="glass-card">
          <h3 className="text-xl mb-6">Schedule Deviation (Top Tasks)</h3>
          {scheduleTasksData.length ? <div style={{ width: '100%', height: 300 }}>
            <ResponsiveContainer>
              <BarChart data={scheduleTasksData} margin={{ top: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" vertical={false} />
                <XAxis dataKey="name" stroke="#94a3b8" />
                <YAxis stroke="#94a3b8" />
                <Tooltip contentStyle={{ backgroundColor: 'var(--bg-dark)', borderColor: 'var(--border-color)', borderRadius: '8px' }} />
                <Legend />
                <Bar dataKey="planned" name="Planned %" fill="var(--accent-purple)" radius={[4, 4, 0, 0]} />
                <Bar dataKey="actual" name="Actual %" fill="var(--accent-orange)" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div> : <p className="text-muted">Upload tasks with planned dates and actual-progress values to calculate schedule deviation.</p>}
        </div>
      </div>

      <div className="grid-cols-2">
        {/* Recovery Options */}
        <div className="glass-card">
          <div className="flex items-center gap-2 mb-6">
            <HardHat className="text-accent-orange" size={24} />
            <h3 className="text-xl">Resource & Recovery Plan</h3>
          </div>
          <div className="flex justify-between mb-4 border-b border-[rgba(255,255,255,0.1)] pb-4">
            <div>
              <p className="text-sm text-muted">Available Crews</p>
              <p className="text-2xl font-bold">{resources?.available_crews ?? 'Unavailable'}</p>
            </div>
            <div className="text-right">
              <p className="text-sm text-muted">Allocated</p>
              <p className="text-2xl font-bold text-accent-blue">{resources?.global_strategy?.allocated_crews ?? 'Unavailable'}</p>
            </div>
          </div>
          <div className="mt-4">
            <h4 className="text-sm uppercase text-muted mb-3">Priority Tasks</h4>
            {recovery?.tasks?.slice(0,3).map(task => (
              <div key={task.task_id} className="flex justify-between items-center mb-3 bg-[rgba(255,255,255,0.02)] p-3 rounded-lg border border-[rgba(255,255,255,0.05)]">
                <div>
                  <p className="font-semibold">{task.task_name || task.task_id}</p>
                  <p className="text-xs text-muted">Gap: {task.schedule_deviation}%</p>
                </div>
                <span className="badge badge-red">{task.priority?.severity || 'HIGH'} Priority</span>
              </div>
            ))}
            {!recovery?.tasks?.length && <p className="text-sm text-muted">Recovery actions are unavailable until a measurable schedule deviation exists.</p>}
          </div>
        </div>

        {/* AI Decision Explainability */}
        <div className="glass-card" style={{ background: 'linear-gradient(145deg, rgba(30,41,59,0.9) 0%, rgba(15,23,42,0.9) 100%)', border: '1px solid rgba(59,130,246,0.3)' }}>
          <div className="flex items-center gap-2 mb-6">
            <Info className="text-accent-blue" size={24} />
            <h3 className="text-xl text-gradient">AI Recommendation</h3>
          </div>
          
          <div className="mb-6 p-4 rounded-xl" style={{ background: 'rgba(59,130,246,0.1)', borderLeft: '4px solid var(--accent-blue)' }}>
            <h4 className="font-semibold mb-2">Recommended Strategy</h4>
            <p className="text-sm">{decision?.recommended_scenario?.description || "Allocate resources to critical path delays."}</p>
          </div>

          <h4 className="text-sm uppercase text-muted mb-3">Why this decision?</h4>
          <ul className="flex flex-col gap-3">
            {decision?.why_this_decision?.map((reason, idx) => (
              <li key={idx} className="flex gap-3 items-start text-sm">
                <CheckCircle className="text-accent-green shrink-0 mt-0.5" size={16} />
                <span className="text-slate-300">{reason}</span>
              </li>
            ))}
            {!decision?.why_this_decision && (
              <li className="text-sm text-muted">Awaiting decision explanations...</li>
            )}
          </ul>
        </div>
      </div>

    </div>
  );
}

export default DashboardView;
