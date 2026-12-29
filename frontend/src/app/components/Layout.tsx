import { NavLink } from "react-router";
import { KeepAliveOutlet } from "./KeepAliveOutlet";
import {
  Bell,
  FolderKanban,
  HelpCircle,
  LayoutDashboard,
  MessageSquareText,
  Network,
  Plus,
  Radar,
  Search,
  Settings,
  User,
} from "lucide-react";

const NAV_ITEMS = [
  { path: "/", label: "总览", icon: LayoutDashboard, color: "text-blue-500", bg: "bg-blue-50 dark:bg-blue-500/10", activeShadow: "shadow-[0_0_15px_rgba(59,130,246,0.5)]" },
  { path: "/files", label: "资源", icon: FolderKanban, color: "text-emerald-500", bg: "bg-emerald-50 dark:bg-emerald-500/10", activeShadow: "shadow-[0_0_15px_rgba(16,185,129,0.5)]" },
  { path: "/search", label: "检索", icon: Search, color: "text-purple-500", bg: "bg-purple-50 dark:bg-purple-500/10", activeShadow: "shadow-[0_0_15px_rgba(168,85,247,0.5)]" },
  { path: "/chat", label: "问答", icon: MessageSquareText, color: "text-orange-500", bg: "bg-orange-50 dark:bg-orange-500/10", activeShadow: "shadow-[0_0_15px_rgba(249,115,22,0.5)]" },
  { path: "/graph", label: "图谱", icon: Network, color: "text-indigo-500", bg: "bg-indigo-50 dark:bg-indigo-500/10", activeShadow: "shadow-[0_0_15px_rgba(99,102,241,0.5)]" },
];

const FOOTER_ITEMS = [
  { label: "设置", icon: Settings },
  { label: "帮助", icon: HelpCircle },
];

export function Layout() {
  return (
    <div className="flex h-screen overflow-hidden font-body-lg text-slate-800 dark:text-zinc-200 relative bg-[#f4f7fc] dark:bg-[#0a0a0a]">
      {/* Soft & Colorful Glassmorphism Background */}
      <div className="absolute inset-0 z-0 pointer-events-none overflow-hidden">
        {/* Soft Pastel Gradient Orbs */}
        <div className="absolute top-[-20%] left-[-10%] w-[50%] h-[60%] rounded-full bg-blue-300/30 dark:bg-blue-600/10 blur-[120px] mix-blend-multiply dark:mix-blend-screen animate-pulse" style={{ animationDuration: '12s' }}></div>
        <div className="absolute top-[10%] right-[-5%] w-[40%] h-[70%] rounded-full bg-purple-300/30 dark:bg-purple-600/10 blur-[120px] mix-blend-multiply dark:mix-blend-screen animate-pulse" style={{ animationDuration: '15s', animationDelay: '2s' }}></div>
        <div className="absolute bottom-[-20%] left-[20%] w-[40%] h-[50%] rounded-full bg-emerald-200/40 dark:bg-emerald-600/10 blur-[100px] mix-blend-multiply dark:mix-blend-screen animate-pulse" style={{ animationDuration: '10s', animationDelay: '5s' }}></div>
        <div className="absolute bottom-[10%] right-[15%] w-[30%] h-[40%] rounded-full bg-orange-200/30 dark:bg-orange-600/10 blur-[100px] mix-blend-multiply dark:mix-blend-screen animate-pulse" style={{ animationDuration: '14s', animationDelay: '1s' }}></div>
      </div>

      <nav className="fixed left-4 top-4 bottom-4 w-[72px] bg-white/70 dark:bg-zinc-900/70 backdrop-blur-2xl rounded-[24px] flex flex-col items-center py-6 z-50 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.2)] border border-white/50 dark:border-white/5 transition-all">
        <div className="mb-8">
          <button
            aria-label="新增资源"
            className="w-[48px] h-[48px] bg-gradient-to-tr from-blue-500 to-purple-500 rounded-[16px] flex items-center justify-center shadow-lg shadow-blue-500/30 hover:shadow-purple-500/40 hover:scale-105 transition-all"
          >
            <Plus className="h-6 w-6 text-white" />
          </button>
        </div>
        <div className="flex-1 flex flex-col gap-4 items-center w-full mt-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                title={item.label}
                aria-label={item.label}
                className={({ isActive }) =>
                  `w-[48px] h-[48px] flex items-center justify-center rounded-[16px] transition-all duration-300 ${
                    isActive
                      ? `${item.bg} ${item.color} ${item.activeShadow} scale-110`
                      : "text-slate-400 dark:text-zinc-500 hover:bg-slate-100 dark:hover:bg-zinc-800 hover:text-slate-600 dark:hover:text-zinc-300"
                  }`
                }
              >
                <Icon className="h-5 w-5" aria-hidden="true" />
              </NavLink>
            );
          })}
        </div>
        <div className="mt-auto flex flex-col gap-4 items-center w-full mb-2">
          {FOOTER_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
            <a
              key={item.label}
              className="w-[48px] h-[48px] flex items-center justify-center rounded-[16px] text-slate-400 dark:text-zinc-500 hover:bg-slate-100 dark:hover:bg-zinc-800 hover:text-slate-600 dark:hover:text-zinc-300 transition-colors"
              href="#"
              title={item.label}
              aria-label={item.label}
            >
              <Icon className="h-5 w-5" aria-hidden="true" />
            </a>
          )})}
          <a
            className="mt-2 w-[44px] h-[44px] rounded-full overflow-hidden border-2 border-transparent hover:border-blue-400 transition-all focus:outline-none focus:ring-2 focus:ring-blue-400 shadow-sm"
            href="#"
            aria-label="用户中心"
          >
            <div className="w-full h-full bg-gradient-to-br from-indigo-100 to-purple-100 dark:from-zinc-800 dark:to-zinc-700 flex items-center justify-center text-indigo-500 dark:text-zinc-400">
              <User className="h-5 w-5" aria-hidden="true" />
            </div>
          </a>
        </div>
      </nav>

      <main className="flex-1 ml-[104px] flex flex-col min-h-screen overflow-y-auto relative z-10">
        <header className="bg-white/50 dark:bg-zinc-950/50 backdrop-blur-xl font-sans text-sm font-semibold tracking-tight docked full-width top-0 sticky z-40 border-b border-slate-200/50 dark:border-white/5 flex justify-between items-center w-full px-8 h-16 text-slate-700 dark:text-zinc-200 shadow-sm">
          <div className="w-1/3" />
          <div className="flex items-center gap-4">
            <button aria-label="传感状态" className="text-zinc-500 dark:text-zinc-400 hover:text-lime-500 dark:hover:text-lime-400 transition-colors p-2 rounded-full hover:bg-zinc-100 dark:hover:bg-zinc-900">
              <Radar className="h-5 w-5" aria-hidden="true" />
            </button>
            <button aria-label="通知" className="text-zinc-500 dark:text-zinc-400 hover:text-lime-500 dark:hover:text-lime-400 transition-colors p-2 rounded-full hover:bg-zinc-100 dark:hover:bg-zinc-900 relative">
              <Bell className="h-5 w-5" aria-hidden="true" />
              <span className="absolute top-1 right-1 w-2 h-2 bg-secondary-fixed rounded-full"></span>
            </button>
            <button aria-label="账号" className="text-zinc-500 dark:text-zinc-400 hover:text-lime-500 dark:hover:text-lime-400 transition-colors p-2 rounded-full hover:bg-zinc-100 dark:hover:bg-zinc-900">
              <User className="h-5 w-5" aria-hidden="true" />
            </button>
          </div>
        </header>

        <KeepAliveOutlet />
      </main>
    </div>
  );
}
