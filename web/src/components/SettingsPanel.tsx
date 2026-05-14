import { useState, useEffect } from 'react';
import { X, Save, Key, Cpu, Globe, Hash, RefreshCw } from 'lucide-react';
import { getConfig } from '../api/client';
import { useChatStore } from '../store';

export function SettingsPanel() {
  const showSettings = useChatStore((s) => s.showSettings);
  const config = useChatStore((s) => s.config);
  const setShowSettings = useChatStore((s) => s.setShowSettings);
  const setConfig = useChatStore((s) => s.setConfig);
  const updateConfig = useChatStore((s) => s.updateConfig);

  const [model, setModel] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [baseUrl, setBaseUrl] = useState('');
  const [maxTokens, setMaxTokens] = useState(16384);
  const [maxTurns, setMaxTurns] = useState(50);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState('');

  // Load config on open
  useEffect(() => {
    if (showSettings) {
      loadConfig();
    }
  }, [showSettings]); // eslint-disable-line react-hooks/exhaustive-deps

  const loadConfig = async () => {
    try {
      const cfg = await getConfig();
      setConfig(cfg);
      setModel(cfg.model);
      setApiKey(''); // Never pre-fill API key
      setBaseUrl(cfg.base_url || '');
      setMaxTokens(cfg.max_tokens);
      setMaxTurns(cfg.max_turns);
    } catch (err) {
      console.error('Failed to load config:', err);
    }
  };

  if (!config) return null;

  const handleSave = async () => {
    setSaving(true);
    setMessage('');
    try {
      const req: Record<string, unknown> = {};
      if (model !== config.model) req.model = model;
      if (apiKey.trim()) req.api_key = apiKey.trim();
      if (baseUrl !== (config.base_url || '')) req.base_url = baseUrl.trim() || null;
      if (maxTokens !== config.max_tokens) req.max_tokens = maxTokens;
      if (maxTurns !== config.max_turns) req.max_turns = maxTurns;

      if (Object.keys(req).length === 0) {
        setMessage('No changes to save');
        setSaving(false);
        return;
      }

      await updateConfig(req);
      setMessage('Configuration saved successfully');
      setApiKey(''); // Clear after save
    } catch (err) {
      setMessage(`Error: ${err instanceof Error ? err.message : 'Failed to save'}`);
    }
    setSaving(false);
  };

  if (!showSettings) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
      <div className="w-full max-w-lg bg-zinc-900 border border-zinc-700 rounded-xl shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-4 border-b border-zinc-800">
          <h2 className="text-base font-semibold text-zinc-200">Settings</h2>
          <button
            onClick={() => setShowSettings(false)}
            className="p-1 rounded hover:bg-zinc-800 text-zinc-400 hover:text-zinc-200 transition-colors"
          >
            <X size={18} />
          </button>
        </div>

        {/* Body */}
        <div className="px-5 py-4 space-y-5">
          {/* Model */}
          <div>
            <label className="flex items-center gap-2 text-sm font-medium text-zinc-300 mb-1.5">
              <Cpu size={14} />
              Model
            </label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full bg-zinc-800 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-100 focus:outline-none focus:border-accent/50"
            >
              {config.available_models.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </div>

          {/* API Key */}
          <div>
            <label className="flex items-center gap-2 text-sm font-medium text-zinc-300 mb-1.5">
              <Key size={14} />
              API Key
              {config.api_key_set && (
                <span className="text-xs text-green-500 ml-1">(configured)</span>
              )}
              {!config.api_key_set && (
                <span className="text-xs text-red-400 ml-1">(not set)</span>
              )}
            </label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={config.api_key_set ? 'Leave blank to keep current key' : 'Enter your Anthropic API key'}
              className="w-full bg-zinc-800 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:border-accent/50"
            />
          </div>

          {/* Base URL */}
          <div>
            <label className="flex items-center gap-2 text-sm font-medium text-zinc-300 mb-1.5">
              <Globe size={14} />
              Base URL
              <span className="text-xs text-zinc-500 font-normal">(optional proxy)</span>
            </label>
            <input
              type="text"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              placeholder="https://api.anthropic.com (default)"
              className="w-full bg-zinc-800 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-100 placeholder-zinc-500 focus:outline-none focus:border-accent/50"
            />
          </div>

          {/* Max Tokens */}
          <div>
            <label className="flex items-center gap-2 text-sm font-medium text-zinc-300 mb-1.5">
              <Hash size={14} />
              Max Output Tokens
            </label>
            <input
              type="number"
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              min={1024}
              max={65536}
              className="w-full bg-zinc-800 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-100 focus:outline-none focus:border-accent/50"
            />
          </div>

          {/* Max Turns */}
          <div>
            <label className="flex items-center gap-2 text-sm font-medium text-zinc-300 mb-1.5">
              <RefreshCw size={14} />
              Max Agent Turns
            </label>
            <input
              type="number"
              value={maxTurns}
              onChange={(e) => setMaxTurns(Number(e.target.value))}
              min={1}
              max={200}
              className="w-full bg-zinc-800 border border-zinc-700 rounded-lg px-3 py-2 text-sm text-zinc-100 focus:outline-none focus:border-accent/50"
            />
          </div>

          {/* Status */}
          {message && (
            <p className={`text-xs ${message.startsWith('Error') ? 'text-red-400' : 'text-green-400'}`}>
              {message}
            </p>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-3 px-5 py-4 border-t border-zinc-800">
          <button
            onClick={() => setShowSettings(false)}
            className="px-4 py-2 text-sm text-zinc-400 hover:text-zinc-200 transition-colors"
          >
            Cancel
          </button>
          <button
            onClick={handleSave}
            disabled={saving}
            className="flex items-center gap-2 px-4 py-2 rounded-lg bg-accent text-white text-sm font-medium hover:bg-accent-light disabled:opacity-50 transition-colors"
          >
            <Save size={14} />
            {saving ? 'Saving...' : 'Save'}
          </button>
        </div>
      </div>
    </div>
  );
}
