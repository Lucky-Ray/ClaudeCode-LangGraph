import { Sidebar } from './Sidebar';
import { ChatArea } from './ChatArea';
import { SettingsPanel } from './SettingsPanel';

export function Layout() {
  return (
    <div className="flex h-screen overflow-hidden">
      <Sidebar />
      <ChatArea />
      <SettingsPanel />
    </div>
  );
}
