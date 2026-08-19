import { Routes, Route, Navigate } from 'react-router';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Layout } from './components/Layout';
import { Dashboard } from './pages/Dashboard';
import { Screener } from './pages/Screener';
import { FactorAnalysis } from './pages/FactorAnalysis';
import { Portfolio } from './pages/Portfolio';
import { Validation } from './pages/Validation';
import { Pipeline } from './pages/Pipeline';
import { LiveMonitor } from './pages/LiveMonitor';
import { DecisionJournal } from './pages/DecisionJournal';
import { DailyDecision } from './pages/DailyDecision';
import { Agents } from './pages/Agents';
import { DataManagement } from './pages/DataManagement';

export default function App() {
  return (
    <ErrorBoundary>
      <Layout>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/screener" element={<Screener />} />
          <Route path="/factors/:code" element={<FactorAnalysis />} />
          <Route path="/factors" element={<FactorAnalysis />} />
          <Route path="/portfolio" element={<Portfolio />} />
          <Route path="/validation" element={<Validation />} />
          <Route path="/pipeline" element={<Pipeline />} />
          <Route path="/monitor" element={<LiveMonitor />} />
          <Route path="/journal" element={<DecisionJournal />} />
          <Route path="/daily" element={<DailyDecision />} />
          <Route path="/agents" element={<Agents />} />
          <Route path="/data" element={<DataManagement />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Layout>
    </ErrorBoundary>
  );
}
