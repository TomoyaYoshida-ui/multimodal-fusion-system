import { FC, useEffect, useRef, useState } from "react";
import { motion } from "motion/react";
import {
  ArrowRight,
  FileText,
  Layers,
  Activity,
  Zap,
  UploadCloud,
  Cpu,
  RefreshCw,
  Brain,
  Network,
  ShieldCheck,
  FolderKanban,
  TrendingUp,
} from "lucide-react";
import { useNavigate } from "react-router";
import {
  AreaChart,
  Area,
  ResponsiveContainer,
  Tooltip,
  YAxis,
  XAxis
} from "recharts";
import {
  DEFAULT_DATABASE_ID,
  getSystemHealth,
  listEntities,
  listFiles,
  listTasks,
  type FileItem,
  type TaskStatusResponse,
} from "../api/client";

type TrendSeries = {
  name: string;
  files: number;
  entities: number;
  tasks: number;
  health: number;
};

type DashboardStats = {
  processedFiles: number;
  entities: number;
  activeQueries: number;
  health: number;
  processedTrend: string;
  entitiesTrend: string;
  activeTrend: string;
  healthTrend: string;
  chartData: TrendSeries[];
  serviceStatus: string;
};

const dayLabels = ["周日", "周一", "周二", "周三", "周四", "周五", "周六"];

const createEmptySeries = (): TrendSeries[] => {
  const days: TrendSeries[] = [];
  const now = new Date();
  for (let i = 6; i >= 0; i -= 1) {
    const day = new Date(now);
    day.setDate(now.getDate() - i);
    days.push({
      name: dayLabels[day.getDay()],
      files: 0,
      entities: 0,
      tasks: 0,
      health: 100,
    });
  }
  return days;
};

const initialStats: DashboardStats = {
  processedFiles: 0,
  entities: 0,
  activeQueries: 0,
  health: 100,
  processedTrend: "稳定",
  entitiesTrend: "稳定",
  activeTrend: "稳定",
  healthTrend: "稳定",
  chartData: createEmptySeries(),
  serviceStatus: "未知",
};

const startOfDay = (date: Date) => {
  const value = new Date(date);
  value.setHours(0, 0, 0, 0);
  return value;
};

const parseTimestamp = (input: string | null | undefined) => {
  if (!input) return null;
  const trimmed = input.trim();
  if (!trimmed) return null;
  const normalized = trimmed.includes(" ") ? trimmed.replace(" ", "T") : trimmed;
  const hasTimezone = /(z|[+\-]\d{2}:?\d{2})$/i.test(normalized);
  const value = new Date(hasTimezone ? normalized : `${normalized}Z`);
  if (Number.isNaN(value.getTime())) return null;
  return value;
};

const formatCompactNumber = (value: number) => {
  return new Intl.NumberFormat("zh-CN", { notation: "compact", maximumFractionDigits: 1 }).format(value);
};

const formatTrend = (current: number, previous: number) => {
  if (previous <= 0) {
    return current > 0 ? "+100.0%" : "稳定";
  }
  const delta = ((current - previous) / previous) * 100;
  if (Math.abs(delta) < 0.1) return "稳定";
  return `${delta > 0 ? "+" : ""}${delta.toFixed(1)}%`;
};

const formatHealthTrend = (current: number, previous: number) => {
  if (Math.abs(current - previous) < 0.1) return "稳定";
  const sign = current >= previous ? "+" : "";
  return `${sign}${(current - previous).toFixed(1)}%`;
};

const fetchAllFiles = async (databaseId: string, pageSize = 100, maxPages = 50) => {
  const firstPage = await listFiles(databaseId, 1, pageSize);
  const totalPages = Math.min(Math.ceil(firstPage.total / pageSize), maxPages);
  if (totalPages <= 1) {
    return firstPage.items;
  }
  const tasks: Promise<Awaited<ReturnType<typeof listFiles>>>[] = [];
  for (let page = 2; page <= totalPages; page += 1) {
    tasks.push(listFiles(databaseId, page, pageSize));
  }
  const restPages = await Promise.all(tasks);
  return [firstPage, ...restPages].flatMap((page) => page.items);
};

const computeDashboardStats = (
  files: FileItem[],
  totalEntities: number,
  runningCount: number,
  pendingCount: number,
  allTasks: TaskStatusResponse[],
  serviceStatus: string
): DashboardStats => {
  const now = new Date();
  const currentDayStart = new Date(now);
  currentDayStart.setDate(now.getDate() - 1);
  const previousDayStart = new Date(now);
  previousDayStart.setDate(now.getDate() - 2);
  const completedFiles = files.filter(
    (file) => file.status === "completed" || file.status === "indexed"
  );
  const failedFiles = files.filter((file) => file.status === "failed");
  const processedFiles = completedFiles.length;
  const activeQueries = runningCount + pendingCount;
  const currentDayProcessed = completedFiles.filter((file) => {
    const value = parseTimestamp(file.processed_at || file.uploaded_at);
    return value ? value >= currentDayStart : false;
  }).length;
  const previousDayProcessed = completedFiles.filter((file) => {
    const value = parseTimestamp(file.processed_at || file.uploaded_at);
    return value ? value >= previousDayStart && value < currentDayStart : false;
  }).length;
  const successfulOrFailed = completedFiles.length + failedFiles.length;
  const completionRate = successfulOrFailed > 0
    ? (completedFiles.length / successfulOrFailed) * 100
    : 100;
  const systemHealthy = serviceStatus === "healthy";
  const health = Math.max(0, Math.min(systemHealthy ? completionRate : completionRate * 0.9, 100));
  const currentDayTasks = allTasks.filter((task) => {
    if (!task.created_at) return false;
    const value = parseTimestamp(task.created_at);
    return value ? value >= currentDayStart : false;
  }).length;
  const previousDayTasks = allTasks.filter((task) => {
    if (!task.created_at) return false;
    const value = parseTimestamp(task.created_at);
    return value ? value >= previousDayStart && value < currentDayStart : false;
  }).length;
  const estimatedEntitiesCurrentDay = processedFiles > 0
    ? Math.round((totalEntities * currentDayProcessed) / processedFiles)
    : 0;
  const estimatedEntitiesPreviousDay = processedFiles > 0
    ? Math.round((totalEntities * previousDayProcessed) / processedFiles)
    : 0;
  const series = createEmptySeries();
  const todayStart = startOfDay(now);
  const dayStarts = series.map((_, index) => {
    const day = new Date(todayStart);
    day.setDate(todayStart.getDate() - (6 - index));
    return day;
  });
  files.forEach((file) => {
    const timestamp = parseTimestamp(file.processed_at || file.uploaded_at);
    if (!timestamp) return;
    const dayTime = startOfDay(timestamp).getTime();
    const dayIndex = dayStarts.findIndex((day) => day.getTime() === dayTime);
    if (dayIndex < 0) return;
    if (file.status === "completed") {
      series[dayIndex].files += 1;
    }
  });
  allTasks.forEach((task) => {
    if (!task.created_at) return;
    const timestamp = parseTimestamp(task.created_at);
    if (!timestamp) return;
    const dayTime = startOfDay(timestamp).getTime();
    const dayIndex = dayStarts.findIndex((day) => day.getTime() === dayTime);
    if (dayIndex < 0) return;
    series[dayIndex].tasks += 1;
  });
  const entitiesPerFile = processedFiles > 0 ? totalEntities / processedFiles : 0;
  series.forEach((day) => {
    day.entities = Math.round(day.files * entitiesPerFile);
  });
  series.forEach((day, index) => {
    const dayDate = dayStarts[index];
    const completedInDay = completedFiles.filter((file) => {
      const timestamp = parseTimestamp(file.processed_at || file.uploaded_at);
      if (!timestamp) return false;
      const value = startOfDay(timestamp);
      return value.getTime() === dayDate.getTime();
    }).length;
    const failedInDay = failedFiles.filter((file) => {
      const timestamp = parseTimestamp(file.processed_at || file.uploaded_at);
      if (!timestamp) return false;
      const value = startOfDay(timestamp);
      return value.getTime() === dayDate.getTime();
    }).length;
    const denominator = completedInDay + failedInDay;
    day.health = denominator > 0 ? Math.round((completedInDay / denominator) * 1000) / 10 : health;
  });
  const currentDayHealth = (() => {
    const dayCompleted = completedFiles.filter((file) => {
      const value = parseTimestamp(file.processed_at || file.uploaded_at);
      return value ? value >= currentDayStart : false;
    }).length;
    const dayFailed = failedFiles.filter((file) => {
      const value = parseTimestamp(file.processed_at || file.uploaded_at);
      return value ? value >= currentDayStart : false;
    }).length;
    return dayCompleted + dayFailed > 0 ? (dayCompleted / (dayCompleted + dayFailed)) * 100 : health;
  })();
  const previousDayHealth = (() => {
    const dayCompleted = completedFiles.filter((file) => {
      const value = parseTimestamp(file.processed_at || file.uploaded_at);
      return value ? value >= previousDayStart && value < currentDayStart : false;
    }).length;
    const dayFailed = failedFiles.filter((file) => {
      const value = parseTimestamp(file.processed_at || file.uploaded_at);
      return value ? value >= previousDayStart && value < currentDayStart : false;
    }).length;
    return dayCompleted + dayFailed > 0 ? (dayCompleted / (dayCompleted + dayFailed)) * 100 : currentDayHealth;
  })();
  return {
    processedFiles,
    entities: totalEntities,
    activeQueries,
    health: Math.round(health * 10) / 10,
    processedTrend: formatTrend(currentDayProcessed, previousDayProcessed),
    entitiesTrend: formatTrend(estimatedEntitiesCurrentDay, estimatedEntitiesPreviousDay),
    activeTrend: formatTrend(currentDayTasks, previousDayTasks),
    healthTrend: formatHealthTrend(currentDayHealth, previousDayHealth),
    chartData: series,
    serviceStatus: systemHealthy ? "运行中" : "降级",
  };
};

const colorMap: Record<string, { bg: string, border: string, text: string, gradient: string }> = {
  cyan: { bg: "bg-blue-50 dark:bg-blue-500/10", border: "border-blue-200 dark:border-blue-500/20", text: "text-blue-500", gradient: "from-blue-500/20 to-transparent" },
  violet: { bg: "bg-purple-50 dark:bg-purple-500/10", border: "border-purple-200 dark:border-purple-500/20", text: "text-purple-500", gradient: "from-purple-500/20 to-transparent" },
  amber: { bg: "bg-orange-50 dark:bg-orange-500/10", border: "border-orange-200 dark:border-orange-500/20", text: "text-orange-500", gradient: "from-orange-500/20 to-transparent" },
  emerald: { bg: "bg-emerald-50 dark:bg-emerald-500/10", border: "border-emerald-200 dark:border-emerald-500/20", text: "text-emerald-500", gradient: "from-emerald-500/20 to-transparent" },
};

const StatCard: FC<{
  title: string;
  value: string;
  icon: FC<any>;
  trend: string;
  color: "cyan" | "violet" | "amber" | "emerald";
  chartColor: string;
  dataKey: string;
  chartData: TrendSeries[];
}> = ({ title, value, icon: Icon, trend, color, chartColor, dataKey, chartData }) => {
  const c = colorMap[color];
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      className="relative overflow-hidden bg-white/70 dark:bg-zinc-900/70 backdrop-blur-xl border border-white/50 dark:border-white/5 rounded-2xl p-6 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] group hover:shadow-[0_8px_30px_rgb(0,0,0,0.08)] dark:hover:shadow-[0_8px_30px_rgb(0,0,0,0.2)] transition-all duration-300"
    >
      <div className={`absolute -right-10 -top-10 w-40 h-40 bg-gradient-to-br ${c.gradient} rounded-full blur-2xl opacity-50 group-hover:opacity-100 transition-opacity duration-500`}></div>
      <div className="flex justify-between items-start mb-6 relative z-10">
        <div>
          <p className="text-slate-500 dark:text-zinc-400 text-xs font-bold tracking-wider uppercase mb-2">{title}</p>
          <h3 className="text-3xl font-black text-slate-800 dark:text-zinc-100 tracking-tight">{value}</h3>
        </div>
        <div className={`p-3 rounded-2xl ${c.bg} border ${c.border} ${c.text} shadow-sm group-hover:scale-110 transition-transform duration-300`}>
          <Icon className="w-6 h-6" />
        </div>
      </div>
    
    <div className="flex items-end justify-between relative z-10 mt-4">
      <div className="flex items-center gap-2 bg-slate-100/50 dark:bg-zinc-800/50 backdrop-blur-sm px-2.5 py-1 rounded-lg border border-slate-200/50 dark:border-zinc-700/50">
        <span className={`text-xs font-bold ${trend === '稳定' ? 'text-emerald-500' : trend.startsWith('+') ? 'text-emerald-500' : 'text-red-500'}`}>{trend}</span>
        <span className="text-[10px] text-slate-400 dark:text-zinc-500 font-medium">较昨日</span>
      </div>
      
      {/* Mini Chart */}
      <div className="h-12 w-28 opacity-70 group-hover:opacity-100 transition-opacity duration-500">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData}>
            <defs>
              <linearGradient id={`color-${dataKey}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={chartColor} stopOpacity={0.3} />
                <stop offset="95%" stopColor={chartColor} stopOpacity={0} />
              </linearGradient>
            </defs>
            <YAxis domain={['dataMin', 'dataMax']} hide />
            <Tooltip
              content={({ active, payload }) => {
                if (active && payload && payload.length) {
                  return (
                    <div className="bg-popover/80 backdrop-blur-md border border-border/50 text-xs p-2 rounded-lg shadow-xl font-mono text-popover-foreground">
                      {payload[0].value}
                    </div>
                  );
                }
                return null;
              }}
              cursor={{ stroke: 'var(--primary)', strokeWidth: 1, strokeDasharray: '4 4', opacity: 0.5 }}
            />
            <Area
              type="monotone"
              dataKey={dataKey}
              stroke={chartColor}
              fillOpacity={1}
              fill={`url(#color-${dataKey})`}
              strokeWidth={2.5}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  </motion.div>
  );
};

const NodeGraphPreview = () => {
  return (
    <div className="relative w-full h-full min-h-[300px] flex items-center justify-center overflow-hidden bg-card rounded-xl border border-border shadow-sm">
      {/* Subtle Grid background */}
      <div className="absolute inset-0 bg-[linear-gradient(to_right,var(--border)_1px,transparent_1px),linear-gradient(to_bottom,var(--border)_1px,transparent_1px)] bg-[size:32px_32px] opacity-[0.2]"></div>

      {/* Central Node */}
      <motion.div
        animate={{ scale: [1, 1.05, 1], boxShadow: ["0 0 10px rgba(47,72,88,0.1)", "0 0 20px rgba(47,72,88,0.2)", "0 0 10px rgba(47,72,88,0.1)"] }}
        transition={{ duration: 4, repeat: Infinity, ease: "easeInOut" }}
        className="absolute z-20 w-16 h-16 bg-card border-2 border-primary rounded-full flex items-center justify-center shadow-md"
      >
        <Brain className="w-8 h-8 text-primary" />
      </motion.div>

      {/* Orbiting Nodes */}
      {[...Array(6)].map((_, i) => {
        const radius = 100 + Math.random() * 50;
        const duration = 20 + Math.random() * 10;
        const delay = Math.random() * -20;
        const size = 6 + Math.random() * 8;
        
        return (
          <motion.div
            key={i}
            className="absolute top-1/2 left-1/2 z-10"
            animate={{ rotate: 360 }}
            transition={{ duration, repeat: Infinity, ease: "linear", delay }}
            style={{ width: radius * 2, height: radius * 2, marginLeft: -radius, marginTop: -radius }}
          >
            <div
              className="absolute top-0 left-1/2 rounded-full bg-secondary border border-primary/50 shadow-sm"
              style={{ width: size, height: size, transform: 'translate(-50%, -50%)' }}
            />
            {/* Connecting line */}
            <div className="absolute top-1/2 left-1/2 w-[1px] bg-gradient-to-t from-primary/20 to-transparent" style={{ height: radius, transform: 'translate(-50%, -100%)' }}></div>
          </motion.div>
        );
      })}
      
      <div className="absolute bottom-4 left-4 z-30 flex items-center gap-2 bg-card px-3 py-1.5 rounded-md border border-border shadow-sm">
        <span className="relative flex h-2 w-2">
          <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-500 opacity-75"></span>
          <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
        </span>
        <span className="text-xs text-muted-foreground">实时分析中</span>
      </div>
    </div>
  );
};

type ActivityItem = {
  id: string;
  action: string;
  detail: string;
  timeLabel: string;
  icon: FC<{ className?: string }>;
  color: string;
  bg: string;
  border: string;
};

const formatRelativeTime = (input: string | null | undefined) => {
  const value = parseTimestamp(input);
  if (!value) return "刚刚";
  const diffSeconds = Math.max(0, Math.floor((Date.now() - value.getTime()) / 1000));
  if (diffSeconds < 60) return `${diffSeconds} 秒前`;
  const diffMinutes = Math.floor(diffSeconds / 60);
  if (diffMinutes < 60) return `${diffMinutes} 分钟前`;
  const diffHours = Math.floor(diffMinutes / 60);
  if (diffHours < 24) return `${diffHours} 小时前`;
  const diffDays = Math.floor(diffHours / 24);
  if (diffDays < 30) return `${diffDays} 天前`;
  return value.toLocaleString("zh-CN", { hour12: false });
};

const toActivityItem = (file: FileItem): ActivityItem => {
  if (file.status === "completed") {
    return {
      id: `${file.file_id}-completed`,
      action: "实体提取完成",
      detail: file.filename,
      timeLabel: formatRelativeTime(file.processed_at || file.uploaded_at),
      icon: Zap,
      color: "text-amber-700",
      bg: "bg-amber-600/10",
      border: "border-amber-600/20",
    };
  }
  if (file.status === "processing" || file.status === "pending") {
    return {
      id: `${file.file_id}-processing`,
      action: "语义索引更新中",
      detail: file.filename,
      timeLabel: formatRelativeTime(file.uploaded_at),
      icon: RefreshCw,
      color: "text-primary",
      bg: "bg-primary/10",
      border: "border-primary/20",
    };
  }
  if (file.status === "failed") {
    return {
      id: `${file.file_id}-failed`,
      action: "处理失败",
      detail: file.error_message || file.filename,
      timeLabel: formatRelativeTime(file.uploaded_at),
      icon: Cpu,
      color: "text-destructive",
      bg: "bg-destructive/10",
      border: "border-destructive/20",
    };
  }
  return {
    id: `${file.file_id}-uploaded`,
    action: "新文档已上传",
    detail: file.filename,
    timeLabel: formatRelativeTime(file.uploaded_at),
    icon: UploadCloud,
    color: "text-emerald-700",
    bg: "bg-emerald-600/10",
    border: "border-emerald-600/20",
  };
};

const ActivityFeed: FC<{
  items: ActivityItem[];
  loading: boolean;
  error: string;
  onRetry: () => void;
  onOpenFiles: () => void;
}> = ({ items, loading, error, onRetry, onOpenFiles }) => {
  if (loading) {
    return (
      <div className="h-full flex items-center justify-center text-sm text-muted-foreground">
        正在加载系统动态...
      </div>
    );
  }

  if (error) {
    return (
      <div className="h-full flex flex-col items-center justify-center gap-3">
        <div className="text-sm text-destructive">{error}</div>
        <button
          onClick={onRetry}
          className="text-sm px-3 py-1.5 rounded-sm border border-border text-primary hover:bg-accent transition-colors"
        >
          重新加载
        </button>
      </div>
    );
  }

  if (!items.length) {
    return (
      <div className="h-full flex flex-col items-center justify-center gap-2">
        <div className="text-sm text-muted-foreground">暂无系统动态</div>
        <button
          onClick={onOpenFiles}
          className="text-sm px-3 py-1.5 rounded-sm border border-border text-primary hover:bg-accent transition-colors"
        >
          去上传文件
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-4 pr-2 custom-scrollbar">
      {items.map((item, i) => (
        <motion.button
          key={item.id}
          initial={{ opacity: 0, x: -10 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ delay: i * 0.08 }}
          onClick={onOpenFiles}
          className="w-full text-left flex gap-4 p-4 rounded-xl hover:bg-secondary border border-transparent hover:border-border transition-all group relative"
        >
          <div className={`flex-shrink-0 w-10 h-10 rounded-lg ${item.bg} flex items-center justify-center border ${item.border} shadow-sm`}>
            <item.icon className={`w-4 h-4 ${item.color}`} />
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-sm font-bold text-foreground truncate group-hover:text-primary transition-colors">{item.action}</p>
            <p className="text-xs text-muted-foreground truncate mt-1">{item.detail}</p>
          </div>
          <div className="flex-shrink-0 text-xs text-muted-foreground self-start mt-1">
            {item.timeLabel}
          </div>
          {i !== items.length - 1 ? (
            <div className="absolute left-9 top-14 bottom-[-16px] w-[1px] bg-border"></div>
          ) : null}
        </motion.button>
      ))}
    </div>
  );
};

export const Dashboard: FC = () => {
  const navigate = useNavigate();
  const [activityItems, setActivityItems] = useState<ActivityItem[]>([]);
  const [activityLoading, setActivityLoading] = useState(true);
  const [activityError, setActivityError] = useState("");
  const [stats, setStats] = useState<DashboardStats>(initialStats);
  const [syncing, setSyncing] = useState(false);
  const syncingRef = useRef(false);
  const pendingForceRef = useRef(false);

  const loadActivityItems = async (
    options?: { showLoading?: boolean; force?: boolean }
  ) => {
    const showLoading = options?.showLoading ?? true;
    const force = options?.force ?? false;
    if (syncingRef.current) {
      if (force) {
        pendingForceRef.current = true;
      }
      return;
    }
    syncingRef.current = true;
    setSyncing(true);
    if (showLoading) {
      setActivityLoading(true);
    }
    setActivityError("");
    try {
      const [files, entitiesResponse, runningTasks, pendingTasks, allTasksResponse, systemHealthResponse] = await Promise.all([
        fetchAllFiles(DEFAULT_DATABASE_ID),
        listEntities(DEFAULT_DATABASE_ID, 1),
        listTasks("running", 1000),
        listTasks("pending", 1000),
        listTasks(undefined, 1000),
        getSystemHealth().catch(() => ({ status: "degraded" })),
      ]);
      const sorted = [...files].sort((a, b) => {
        const aTime = parseTimestamp(a.processed_at || a.uploaded_at)?.getTime() ?? 0;
        const bTime = parseTimestamp(b.processed_at || b.uploaded_at)?.getTime() ?? 0;
        return bTime - aTime;
      });
      setActivityItems(sorted.slice(0, 8).map(toActivityItem));
      setStats(
        computeDashboardStats(
          files,
          entitiesResponse.total,
          runningTasks.total,
          pendingTasks.total,
          allTasksResponse.items,
          systemHealthResponse.status || "degraded"
        )
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : "系统动态加载失败";
      setActivityError(message);
      setActivityItems([]);
      setStats(initialStats);
    } finally {
      syncingRef.current = false;
      setSyncing(false);
      if (showLoading) {
        setActivityLoading(false);
      }
      if (pendingForceRef.current) {
        pendingForceRef.current = false;
        await loadActivityItems({ showLoading: false, force: true });
      }
    }
  };

  useEffect(() => {
    void loadActivityItems();
  }, []);

  const handleForceRefresh = async () => {
    await loadActivityItems({ showLoading: true, force: true });
  };

  return (
    <div className="p-8 flex flex-col gap-6 max-w-[1600px] mx-auto w-full relative z-10">
      {/* Header Section */}
      <div className="flex justify-between items-end mb-4">
        <div>
          <h1 className="text-3xl font-black text-slate-800 dark:text-zinc-100 mb-2">系统控制台</h1>
          <p className="text-sm font-medium text-slate-500 dark:text-zinc-400">实时概览多模态处理和知识提取状态。</p>
        </div>
        <div className="flex gap-4">
          <button onClick={() => navigate("/files")} className="bg-white/80 dark:bg-zinc-800/80 backdrop-blur-md text-slate-700 dark:text-zinc-200 border border-slate-200 dark:border-zinc-700 px-5 py-2.5 rounded-xl text-sm font-bold flex items-center gap-2 hover:bg-slate-50 dark:hover:bg-zinc-700 transition-all shadow-sm hover:shadow">
            <UploadCloud className="h-[18px] w-[18px] text-blue-500" aria-hidden="true" />
            上传新文件
          </button>
          <button onClick={() => handleForceRefresh()} className="bg-gradient-to-r from-blue-500 to-indigo-500 text-white px-5 py-2.5 rounded-xl text-sm font-bold flex items-center gap-2 hover:shadow-lg hover:shadow-blue-500/30 transition-all hover:scale-105">
            <RefreshCw className={`h-[18px] w-[18px] ${syncing ? 'animate-spin' : ''}`} aria-hidden="true" />
            同步数据
          </button>
        </div>
      </div>

      {/* Metrics Bento Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {/* Metric 1: System Health */}
        <div className="bg-gradient-to-br from-blue-500 to-indigo-600 text-white rounded-2xl p-6 relative overflow-hidden border border-white/10 shadow-[0_8px_30px_rgb(0,0,0,0.12)] flex flex-col justify-between group hover:scale-[1.02] transition-transform duration-300">
          <div className="absolute top-0 right-0 w-32 h-32 bg-white/10 rounded-full blur-2xl -mr-10 -mt-10 pointer-events-none group-hover:bg-white/20 transition-colors duration-500"></div>
          <div className="flex justify-between items-start mb-4 relative z-10">
            <span className="text-xs font-bold tracking-wider text-blue-100 uppercase">系统健康度</span>
            <div className="p-2 bg-white/20 rounded-xl backdrop-blur-sm">
              <ShieldCheck className="h-5 w-5 text-white" aria-hidden="true" />
            </div>
          </div>
          <div className="relative z-10 flex items-end gap-2">
            <span className="text-5xl font-black tracking-tight">{stats.health.toFixed(1)}</span>
            <span className="text-sm font-medium text-blue-200 pb-1">%</span>
          </div>
          <div className="mt-4 flex items-center gap-2 bg-black/10 backdrop-blur-sm px-2.5 py-1 rounded-lg w-fit border border-white/10">
             <span className="text-xs font-bold text-white">{stats.healthTrend}</span>
             <span className="text-[10px] text-blue-200">较昨日</span>
          </div>
        </div>

        {/* Metric 2: Processed Files */}
        <div className="bg-gradient-to-br from-emerald-50 to-emerald-100/50 dark:from-emerald-900/20 dark:to-emerald-900/5 backdrop-blur-xl rounded-2xl p-6 border border-emerald-200/50 dark:border-emerald-800/30 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] flex flex-col justify-between group hover:shadow-[0_8px_30px_rgb(16,185,129,0.1)] transition-all duration-300">
          <div className="absolute -right-10 -top-10 w-40 h-40 bg-gradient-to-br from-emerald-500/20 to-transparent rounded-full blur-2xl opacity-50 group-hover:opacity-100 transition-opacity duration-500"></div>
          <div className="flex justify-between items-start mb-4 relative z-10">
            <span className="text-xs font-bold tracking-wider text-emerald-700 dark:text-emerald-400 uppercase">已处理文件</span>
            <div className="p-2 bg-white/60 dark:bg-emerald-500/10 rounded-xl border border-emerald-200 dark:border-emerald-500/20 text-emerald-600 dark:text-emerald-400 shadow-sm group-hover:scale-110 transition-transform duration-300">
              <FolderKanban className="h-5 w-5" aria-hidden="true" />
            </div>
          </div>
          <div className="relative z-10">
            <span className="text-4xl font-black text-emerald-900 dark:text-emerald-50">{formatCompactNumber(stats.processedFiles)}</span>
            <div className="flex items-center gap-2 mt-4 bg-white/60 dark:bg-emerald-900/30 backdrop-blur-sm px-2.5 py-1 rounded-lg border border-emerald-200/50 dark:border-emerald-800/50 w-fit">
              <TrendingUp className="h-4 w-4 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
              <span className="text-xs font-bold text-emerald-600 dark:text-emerald-400">{stats.processedTrend}</span>
              <span className="text-[10px] text-emerald-700/60 dark:text-emerald-400/60 font-medium">较昨日</span>
            </div>
          </div>
        </div>

        {/* Metric 3: Entities Extracted */}
        <div className="bg-gradient-to-br from-purple-50 to-purple-100/50 dark:from-purple-900/20 dark:to-purple-900/5 backdrop-blur-xl rounded-2xl p-6 border border-purple-200/50 dark:border-purple-800/30 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] flex flex-col justify-between group hover:shadow-[0_8px_30px_rgb(168,85,247,0.1)] transition-all duration-300">
          <div className="absolute -right-10 -top-10 w-40 h-40 bg-gradient-to-br from-purple-500/20 to-transparent rounded-full blur-2xl opacity-50 group-hover:opacity-100 transition-opacity duration-500"></div>
          <div className="flex justify-between items-start mb-4 relative z-10">
            <span className="text-xs font-bold tracking-wider text-purple-700 dark:text-purple-400 uppercase">已提取实体</span>
            <div className="p-2 bg-white/60 dark:bg-purple-500/10 rounded-xl border border-purple-200 dark:border-purple-500/20 text-purple-600 dark:text-purple-400 shadow-sm group-hover:scale-110 transition-transform duration-300">
              <Network className="h-5 w-5" aria-hidden="true" />
            </div>
          </div>
          <div className="relative z-10">
            <span className="text-4xl font-black text-purple-900 dark:text-purple-50">{formatCompactNumber(stats.entities)}</span>
            <div className="flex items-center gap-2 mt-4 bg-white/60 dark:bg-purple-900/30 backdrop-blur-sm px-2.5 py-1 rounded-lg border border-purple-200/50 dark:border-purple-800/50 w-fit">
              <span className="text-xs font-bold text-purple-600 dark:text-purple-400">{stats.entitiesTrend}</span>
              <span className="text-[10px] text-purple-700/60 dark:text-purple-400/60 font-medium">较昨日</span>
            </div>
          </div>
        </div>

        {/* Metric 4: Active Tasks */}
        <div className="bg-gradient-to-br from-orange-50 to-orange-100/50 dark:from-orange-900/20 dark:to-orange-900/5 backdrop-blur-xl rounded-2xl p-6 border border-orange-200/50 dark:border-orange-800/30 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] flex flex-col justify-between relative group hover:shadow-[0_8px_30px_rgb(249,115,22,0.1)] transition-all duration-300">
          <div className="absolute -right-10 -top-10 w-40 h-40 bg-gradient-to-br from-orange-500/20 to-transparent rounded-full blur-2xl opacity-50 group-hover:opacity-100 transition-opacity duration-500"></div>
          <div className="flex justify-between items-start mb-4 relative z-10">
            <span className="text-xs font-bold tracking-wider text-orange-700 dark:text-orange-400 uppercase">活跃任务</span>
            <div className="w-2.5 h-2.5 rounded-full bg-orange-500 animate-pulse shadow-[0_0_8px_rgba(249,115,22,0.8)]"></div>
          </div>
          <div className="flex items-center gap-5 relative z-10">
            <div className="relative w-16 h-16 flex items-center justify-center">
              <svg className="w-full h-full transform -rotate-90" viewBox="0 0 36 36">
                <path className="text-orange-200 dark:text-orange-900/50" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" fill="none" stroke="currentColor" strokeWidth="4"></path>
                <path className="text-orange-500" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" fill="none" stroke="currentColor" strokeDasharray="75, 100" strokeWidth="4" strokeLinecap="round"></path>
              </svg>
              <span className="absolute text-xl font-black text-orange-900 dark:text-orange-50">{stats.activeQueries}</span>
            </div>
            <div className="flex flex-col gap-1.5">
              <span className="text-sm font-bold text-orange-800 dark:text-orange-200">处理队列中</span>
              <span className="text-xs text-orange-600 dark:text-orange-400 font-medium bg-white/60 dark:bg-orange-900/30 border border-orange-200/50 dark:border-orange-800/50 px-2 py-0.5 rounded-md w-fit">预计: {stats.activeTrend}</span>
            </div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 mt-2">
        <div className="lg:col-span-8 flex flex-col gap-6">
          <div className="bg-gradient-to-br from-blue-50/50 to-indigo-50/50 dark:from-blue-900/10 dark:to-indigo-900/10 backdrop-blur-xl rounded-2xl p-6 border border-blue-100/50 dark:border-blue-800/30 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] h-96 flex flex-col transition-all duration-300">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-lg font-bold text-slate-800 dark:text-zinc-100 flex items-center gap-2">
                <span className="w-1.5 h-6 bg-blue-500 rounded-full shadow-sm"></span>
                数据摄入趋势
              </h2>
            </div>
            <div className="flex-1 w-full h-full mt-2 min-h-[200px]">
              <ResponsiveContainer width="100%" height="100%" minHeight={200}>
                <AreaChart data={stats.chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <defs>
                    <linearGradient id="colorFiles" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.2} />
                      <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                    </linearGradient>
                    <linearGradient id="colorEntities" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#10b981" stopOpacity={0.2} />
                      <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <XAxis 
                    dataKey="name" 
                    axisLine={false} 
                    tickLine={false} 
                    tick={{ fill: '#94a3b8', fontSize: 12, fontWeight: 500 }} 
                    dy={10}
                  />
                  <YAxis 
                    tickFormatter={(val) => formatCompactNumber(val)} 
                    axisLine={false} 
                    tickLine={false} 
                    tick={{ fill: '#94a3b8', fontSize: 12, fontWeight: 500 }} 
                  />
                  <Tooltip
                    content={({ active, payload, label }) => {
                      if (active && payload && payload.length) {
                        return (
                          <div className="bg-white/90 dark:bg-zinc-900/90 backdrop-blur-md border border-slate-200 dark:border-zinc-800 p-4 rounded-xl shadow-xl text-sm">
                            <p className="text-slate-500 dark:text-zinc-400 mb-3 font-bold">{label}</p>
                            {payload.map((entry, index) => (
                              <div key={index} className="flex items-center gap-3 mb-2 last:mb-0">
                                <div className="w-2.5 h-2.5 rounded-full shadow-sm" style={{ backgroundColor: entry.color }}></div>
                                <span className="text-slate-600 dark:text-zinc-300 font-medium">{entry.name}:</span>
                                <span className="text-slate-800 dark:text-zinc-100 font-black">{entry.value}</span>
                              </div>
                            ))}
                          </div>
                        );
                      }
                      return null;
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="entities"
                    name="提取实体数"
                    stroke="#10b981"
                    fillOpacity={1}
                    fill="url(#colorEntities)"
                    strokeWidth={3}
                  />
                  <Area
                    type="monotone"
                    dataKey="files"
                    name="处理文件数"
                    stroke="#3b82f6"
                    fillOpacity={1}
                    fill="url(#colorFiles)"
                    strokeWidth={3}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-gradient-to-br from-indigo-50/50 to-violet-50/50 dark:from-indigo-900/10 dark:to-violet-900/10 backdrop-blur-xl rounded-2xl p-8 border border-indigo-100/50 dark:border-indigo-800/30 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] relative overflow-hidden h-64 flex flex-col justify-between group transition-transform duration-300 hover:scale-[1.01] hover:shadow-[0_8px_30px_rgb(0,0,0,0.08)]">
            <div className="absolute inset-0 opacity-5 bg-[url('data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNDAiIGhlaWdodD0iNDAiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+PGNpcmNsZSBjeD0iMjAiIGN5PSIyMCIgcj0iMiIgZmlsbD0iI2M3ZjI2NCIvPjwvc3ZnPg==')] pointer-events-none group-hover:opacity-10 transition-opacity duration-700"></div>
            <div className="absolute top-0 right-0 w-64 h-64 bg-indigo-500/10 rounded-full blur-3xl -mr-20 -mt-20 pointer-events-none group-hover:bg-indigo-500/20 transition-colors duration-500"></div>
            <div className="relative z-10 flex justify-between items-start">
              <div>
                <h2 className="text-2xl font-black text-slate-800 dark:text-zinc-100">知识图谱网络</h2>
                <p className="text-sm text-indigo-600/70 dark:text-indigo-400/70 mt-2 font-medium">探索庞大语料库中的隐式关系与连接密度。</p>
              </div>
              <div className="p-3 bg-white/60 dark:bg-indigo-500/10 rounded-xl border border-indigo-200/50 dark:border-indigo-500/20 text-indigo-500 shadow-sm group-hover:scale-110 transition-transform duration-300">
                <Network className="h-6 w-6" aria-hidden="true" />
              </div>
            </div>
            <div className="relative z-10 flex justify-between items-end">
              <div className="flex gap-8">
                <div className="flex flex-col gap-1">
                  <span className="text-[11px] font-bold text-indigo-500/70 dark:text-indigo-400/70 uppercase tracking-widest">总节点数</span>
                  <span className="text-3xl font-black text-slate-800 dark:text-zinc-100">{formatCompactNumber(stats.entities)}</span>
                </div>
                <div className="flex flex-col gap-1">
                  <span className="text-[11px] font-bold text-indigo-500/70 dark:text-indigo-400/70 uppercase tracking-widest">预测边数</span>
                  <span className="text-3xl font-black text-slate-800 dark:text-zinc-100">{formatCompactNumber(Math.round(stats.entities * 2.5))}</span>
                </div>
              </div>
              <button onClick={() => navigate("/graph")} className="bg-indigo-500 hover:bg-indigo-400 text-white font-bold text-sm px-5 py-2.5 rounded-xl flex items-center gap-2 shadow-lg shadow-indigo-500/30 hover:shadow-indigo-500/50 transition-all hover:scale-105">
                打开探索器 <ArrowRight className="h-[18px] w-[18px]" aria-hidden="true" />
              </button>
            </div>
          </div>
        </div>

        <div className="lg:col-span-4 flex flex-col gap-6">
          <div className="bg-gradient-to-br from-emerald-50/50 to-teal-50/50 dark:from-emerald-900/10 dark:to-teal-900/10 backdrop-blur-xl rounded-2xl border border-emerald-100/50 dark:border-emerald-800/30 shadow-[0_8px_30px_rgb(0,0,0,0.04)] dark:shadow-[0_8px_30px_rgb(0,0,0,0.1)] flex flex-col h-full min-h-[600px] overflow-hidden">
            <div className="p-6 border-b border-emerald-100/50 dark:border-emerald-800/30 flex justify-between items-center bg-white/40 dark:bg-zinc-900/40">
              <h2 className="text-lg font-bold text-slate-800 dark:text-zinc-100 flex items-center gap-2">
                <span className="w-1.5 h-6 bg-emerald-500 rounded-full shadow-sm"></span>
                系统动态
              </h2>
              <span className="px-2.5 py-1 bg-emerald-100/80 dark:bg-emerald-500/20 text-emerald-700 dark:text-emerald-400 rounded-md text-[10px] font-black uppercase tracking-widest border border-emerald-200/80 dark:border-emerald-500/30 shadow-sm">实时监控</span>
            </div>
            <div className="p-6 flex-1 overflow-y-auto flex flex-col gap-6">
              {activityItems.slice(0, 4).map((item, i) => (
                <div key={i} className="flex gap-4 items-start group">
                  <div className={`mt-0.5 flex-shrink-0 w-8 h-8 rounded-full ${item.bg} flex items-center justify-center border border-white/80 dark:border-white/10 shadow-sm group-hover:scale-110 transition-transform`}>
                    <item.icon className={`h-4 w-4 ${item.color}`} />
                  </div>
                  <div className="flex flex-col flex-1 pb-5 border-b border-emerald-100/30 dark:border-emerald-800/30 group-last:border-0">
                    <div className="flex justify-between items-baseline mb-1.5">
                      <span className="text-sm font-bold text-slate-800 dark:text-zinc-200">{item.detail}</span>
                      <span className="text-[11px] font-medium text-slate-500 dark:text-zinc-500">{item.timeLabel}</span>
                    </div>
                    <p className={`text-xs font-medium ${item.action === '处理失败' ? 'text-red-500' : 'text-slate-600 dark:text-zinc-400'}`}>{item.action}</p>
                  </div>
                </div>
              ))}
            </div>
            <div className="p-4 border-t border-emerald-100/50 dark:border-emerald-800/30 bg-white/40 dark:bg-zinc-900/40">
              <button onClick={() => navigate("/files")} className="w-full py-2.5 text-center text-sm font-bold text-slate-600 dark:text-zinc-400 hover:text-emerald-600 dark:hover:text-emerald-400 hover:bg-white/80 dark:hover:bg-zinc-800/80 rounded-xl transition-all shadow-sm">查看完整日志</button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
