import { FC, useEffect, useMemo, useRef, useState } from "react";
import {
  Send,
  Bot,
  FileText,
  PlayCircle,
  Loader2,
  X,
  CircleDot,
  CheckCircle2,
  Circle,
  Clock,
  AlertCircle,
  Brain,
  Sparkles,
  ChevronDown,
  ChevronUp,
  RefreshCw,
} from "lucide-react";
import {
  ChatHistoryItem,
  ChatStreamEvent,
  DEFAULT_DATABASE_ID,
  getFileDownloadUrl,
  runChatStream,
  SourceCitation,
  ThinkingStep,
  EvidenceFragment,
} from "../api/client";
import {
  FileSourcePicker,
  type SelectedFileSource,
} from "../components/FileSourcePicker";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
  sources?: SourceCitation[];
};

type ChatSession = {
  messages: ChatMessage[];
  conversationId?: string;
  useMemPalace: boolean;
  sources: SourceCitation[];
  selectedFiles: SelectedFileSource[];
};

const CHAT_SESSION_KEY = "smart-chat-session";

const DEFAULT_MESSAGES: ChatMessage[] = [
  {
    role: "assistant",
    content: "你好，我已连接到后端知识库。你可以直接提问，我会基于检索结果给出带来源的回答。",
  },
];

function loadChatSession(): ChatSession | null {
  try {
    const raw = sessionStorage.getItem(CHAT_SESSION_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as ChatSession;
    if (!Array.isArray(parsed.messages)) return null;
    return parsed;
  } catch {
    return null;
  }
}

export const SmartChat: FC = () => {
  const savedSession = loadChatSession();
  const [input, setInput] = useState("");
  const [showContext, setShowContext] = useState(true);
  const [isSending, setIsSending] = useState(false);
  const [useMemPalace, setUseMemPalace] = useState(savedSession?.useMemPalace ?? true);
  const [conversationId, setConversationId] = useState<string | undefined>(
    savedSession?.conversationId
  );
  const [sources, setSources] = useState<SourceCitation[]>(savedSession?.sources ?? []);
  const [activeSourceMessageIndex, setActiveSourceMessageIndex] = useState<number | null>(null);
  const [agentTrace, setAgentTrace] = useState<Array<Record<string, unknown>>>([]);
  const [routerTopology, setRouterTopology] = useState<string>("");
  const [errorMessage, setErrorMessage] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>(
    savedSession?.messages ?? DEFAULT_MESSAGES
  );
  const [selectedFiles, setSelectedFiles] = useState<SelectedFileSource[]>(
    savedSession?.selectedFiles ?? []
  );
  const [streamingContent, setStreamingContent] = useState<string>("");
  const [currentAgentStep, setCurrentAgentStep] = useState<ChatStreamEvent | null>(null);
  const [thinkingSteps, setThinkingSteps] = useState<ThinkingStep[]>([]);
  const [currentStepId, setCurrentStepId] = useState<string | null>(null);
  const [reasoningText, setReasoningText] = useState<string>("");
  const [evidences, setEvidences] = useState<EvidenceFragment[]>([]);
  const [expandedSteps, setExpandedSteps] = useState<Set<string>>(new Set());
  const [isThinkingPanelExpanded, setIsThinkingPanelExpanded] = useState(true);

  // 自动滚动相关 refs
  const messagesContainerRef = useRef<HTMLDivElement>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // 自动滚动到底部
  const scrollToBottom = () => {
    if (messagesContainerRef.current) {
      messagesContainerRef.current.scrollTop = messagesContainerRef.current.scrollHeight;
    }
  };

  // 组件挂载时滚动到底部（处理刷新场景）
  useEffect(() => {
    const timer = setTimeout(() => {
      scrollToBottom();
    }, 100);
    return () => clearTimeout(timer);
  }, []);

  // 流式内容变化时自动滚动
  useEffect(() => {
    if (streamingContent) {
      scrollToBottom();
    }
  }, [streamingContent]);

  // 消息列表变化时也滚动
  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  useEffect(() => {
    const session: ChatSession = {
      messages,
      conversationId,
      useMemPalace,
      sources,
      selectedFiles,
    };
    sessionStorage.setItem(CHAT_SESSION_KEY, JSON.stringify(session));
  }, [messages, conversationId, useMemPalace, sources, selectedFiles]);

  const historyPayload = useMemo<ChatHistoryItem[]>(
    () =>
      messages.map((message) => ({
        role: message.role,
        content: message.content,
      })),
    [messages]
  );

  const displayedSources = useMemo(() => {
    if (activeSourceMessageIndex !== null) {
      const message = messages[activeSourceMessageIndex];
      if (message?.role === "assistant" && message.sources?.length) {
        return message.sources;
      }
    }
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const message = messages[i];
      if (message.role === "assistant" && message.sources?.length) {
        return message.sources;
      }
    }
    return sources;
  }, [activeSourceMessageIndex, messages, sources]);

  // 用于取消进行中的请求
  const abortControllerRef = useRef<AbortController | null>(null);

  const toggleStepExpansion = (stepId: string) => {
    setExpandedSteps((prev) => {
      const next = new Set(prev);
      if (next.has(stepId)) {
        next.delete(stepId);
      } else {
        next.add(stepId);
      }
      return next;
    });
  };

  const overallProgress = useMemo(() => {
    if (thinkingSteps.length === 0) return 0;
    const completedSteps = thinkingSteps.filter(
      (s) => s.status === "completed" || s.status === "error"
    ).length;
    const runningStep = thinkingSteps.find((s) => s.status === "running");
    const runningProgress = runningStep ? runningStep.progress / 100 : 0;
    return Math.round(
      ((completedSteps + runningProgress) / thinkingSteps.length) * 100
    );
  }, [thinkingSteps]);

  const currentStepIndex = useMemo(() => {
    const runningIndex = thinkingSteps.findIndex((s) => s.status === "running");
    if (runningIndex !== -1) return runningIndex + 1;
    const completedCount = thinkingSteps.filter((s) => s.status === "completed").length;
    if (completedCount === thinkingSteps.length) return thinkingSteps.length;
    return 0;
  }, [thinkingSteps]);

  const sendMessage = async () => {
    if (!input.trim() || isSending) return;
    
    // 取消之前的请求
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    
    const nextQuestion = input.trim();
    setInput("");
    setErrorMessage("");
    setMessages((prev) => [...prev, { role: "user", content: nextQuestion }]);
    setIsSending(true);
    setStreamingContent("");
    setCurrentAgentStep(null);
    setRouterTopology("");
    setAgentTrace([]);
    setThinkingSteps([]);
    setCurrentStepId(null);
    setReasoningText("");
    setEvidences([]);
    setExpandedSteps(new Set());
    setIsThinkingPanelExpanded(true);

    // 创建新的 AbortController
    const abortController = new AbortController();
    abortControllerRef.current = abortController;

    try {
      const stream = runChatStream(
        DEFAULT_DATABASE_ID,
        nextQuestion,
        [...historyPayload, { role: "user", content: nextQuestion }],
        conversationId,
        {
          useGraph: true,
          useMemPalace,
          fileIds: selectedFiles.map((file) => file.file_id),
        },
        abortController.signal
      );

      let localStreamingContent = "";

      for await (const event of stream) {
        switch (event.type) {
          case "router":
            setRouterTopology(event.topology || "");
            break;
          case "step":
            setCurrentAgentStep(event);
            break;
          case "content":
            localStreamingContent += event.content || "";
            setStreamingContent(localStreamingContent);
            break;
          case "plan_created":
            if (event.plan) {
              setThinkingSteps(event.plan);
            }
            break;
          case "step_started":
            if (event.step_id) {
              setCurrentStepId(event.step_id);
              setThinkingSteps((prev) =>
                prev.map((step) =>
                  step.step_id === event.step_id
                    ? { ...step, status: "running" as const }
                    : step
                )
              );
            }
            break;
          case "step_progress":
            if (event.step_id && event.progress != null) {
              setThinkingSteps((prev) =>
                prev.map((step) =>
                  step.step_id === event.step_id
                    ? { ...step, progress: event.progress }
                    : step
                )
              );
            }
            break;
          case "step_completed":
            if (event.step_id) {
              setThinkingSteps((prev) =>
                prev.map((step) =>
                  step.step_id === event.step_id
                    ? { ...step, status: "completed" as const, progress: 100 }
                    : step
                )
              );
              setCurrentStepId(null);
            }
            break;
          case "reasoning":
            if (event.reasoning) {
              setReasoningText((prev) => prev + event.reasoning);
            }
            break;
          case "evidence_found":
            if (event.evidence) {
              setEvidences((prev) => [...prev, event.evidence]);
            }
            break;
          case "end":
            setConversationId((event as any).conversation_id || conversationId);
            const nextSources = event.sources || [];
            setSources(nextSources);
            setAgentTrace(event.trace || []);
            setRouterTopology(event.router_topology || "");
            setMessages((prev) => [
              ...prev,
              {
                role: "assistant",
                content: localStreamingContent || "未返回有效回答。",
                sources: nextSources,
              },
            ]);
            setStreamingContent("");
            setCurrentAgentStep(null);
            break;
          case "error":
            throw new Error(event.message || "流式问答失败");
        }
      }
    } catch (error) {
      // 忽略取消请求的错误
      if (error instanceof Error && error.name === 'AbortError') {
        console.log("请求已取消");
        return;
      }
      const message = error instanceof Error ? error.message : "问答请求失败";
      setErrorMessage(message);
      setStreamingContent("");
      setCurrentAgentStep(null);
    } finally {
      setIsSending(false);
      abortControllerRef.current = null;
    }
  };

  return (
    <div className="flex-1 flex overflow-hidden h-full">
      {/* Chat Interface (Center) */}
      <section className="flex-1 flex flex-col bg-transparent p-6 pb-0 relative">
        {/* Message Stream */}
        <div 
          ref={messagesContainerRef}
          className="flex-1 overflow-y-auto space-y-6 pr-4 pb-24 custom-scrollbar"
        >
          {/* System Prompt / Intro */}
          <div className="flex justify-center mb-8">
            <span className="bg-white/50 dark:bg-zinc-800/50 backdrop-blur-md text-zinc-600 dark:text-zinc-300 px-4 py-1.5 rounded-full text-xs font-medium border border-white/60 dark:border-white/10 shadow-sm">
              {selectedFiles.length > 0
                ? `已限定 ${selectedFiles.length} 份资料`
                : routerTopology
                  ? `Agent · ${routerTopology}${useMemPalace ? " · MemPalace" : ""}`
                  : useMemPalace
                    ? "全库检索 · Agent · MemPalace"
                    : "全库检索 · Agent 增强"}
            </span>
          </div>

          {messages.map((message, index) =>
            message.role === "user" ? (
              <div key={`${message.role}-${index}`} className="flex flex-col items-end gap-2">
                <div className="bg-gradient-to-br from-blue-500 to-indigo-600 text-white p-4 rounded-2xl rounded-tr-sm max-w-[80%] text-sm whitespace-pre-wrap shadow-md shadow-blue-500/20">
                  {message.content}
                </div>
              </div>
            ) : (
              <div
                key={`${message.role}-${index}`}
                className="flex flex-col items-start gap-2"
                onClick={() => {
                  if (message.sources?.length) {
                    setActiveSourceMessageIndex(index);
                  }
                }}
              >
                <div className="flex gap-3">
                  <div className="w-8 h-8 rounded-full bg-gradient-to-br from-cyan-400 to-blue-500 flex items-center justify-center shrink-0 shadow-sm">
                    <Bot className="text-white w-[18px] h-[18px]" />
                  </div>
                  <div
                    className={`bg-white/80 dark:bg-zinc-800/80 backdrop-blur-xl border p-5 rounded-2xl rounded-tl-sm max-w-[90%] text-sm text-zinc-800 dark:text-zinc-200 shadow-[0_8px_30px_rgb(0,0,0,0.04)] prose prose-sm prose-p:leading-relaxed prose-headings:text-zinc-900 dark:prose-headings:text-zinc-100 prose-a:text-blue-500 ${
                      message.sources?.length
                        ? activeSourceMessageIndex === index
                          ? "border-cyan-400 ring-2 ring-cyan-400/20 cursor-pointer"
                          : "border-white/50 dark:border-white/10 cursor-pointer hover:border-cyan-300/70"
                        : "border-white/50 dark:border-white/10"
                    }`}
                  >
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {message.content}
                    </ReactMarkdown>
                  </div>
                </div>
              </div>
            )
          )}
          
          {isSending && (
            <div className="flex flex-col items-start gap-3 mt-4">
              {currentAgentStep && currentAgentStep.status === "start" && (
                <div className="flex items-center gap-2 text-xs text-zinc-500 dark:text-zinc-400">
                  <CircleDot className="w-3 h-3 text-cyan-500 animate-pulse" />
                  <span>
                    Step {currentAgentStep.step}: {currentAgentStep.action?.replace(/_/g, " ")}...
                  </span>
                  {currentAgentStep.hits != null && (
                    <span className="text-cyan-600 dark:text-cyan-400">
                      · {currentAgentStep.hits} hits
                    </span>
                  )}
                </div>
              )}
              <div className="flex gap-3">
                <div className="w-8 h-8 rounded-full bg-gradient-to-br from-cyan-400 to-blue-500 flex items-center justify-center shrink-0 shadow-sm">
                  {streamingContent ? (
                    <Bot className="text-white w-[18px] h-[18px]" />
                  ) : (
                    <Loader2 className="w-[18px] h-[18px] animate-spin text-white" />
                  )}
                </div>
                <div
                  className={`bg-white/80 dark:bg-zinc-800/80 backdrop-blur-xl border p-5 rounded-2xl rounded-tl-sm max-w-[90%] text-sm text-zinc-800 dark:text-zinc-200 shadow-[0_8px_30px_rgb(0,0,0,0.04)] prose prose-sm prose-p:leading-relaxed prose-headings:text-zinc-900 dark:prose-headings:text-zinc-100 prose-a:text-blue-500 ${
                    streamingContent ? "border-cyan-300/50" : "border-white/50 dark:border-white/10"
                  }`}
                >
                  {streamingContent ? (
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                      {streamingContent}
                    </ReactMarkdown>
                  ) : (
                    <span className="text-zinc-400">
                      {currentAgentStep
                        ? `正在执行 ${currentAgentStep.action?.replace(/_/g, " ")}...`
                        : "正在分析问题..."}
                    </span>
                  )}
                  {streamingContent && (
                    <span className="inline-block w-2 h-4 bg-cyan-400 ml-0.5 animate-pulse"></span>
                  )}
                  
                  {/* 滚动锚点 - 确保流式内容时自动滚动 */}
                  <div ref={messagesEndRef} className="h-px" />
                </div>
              </div>
            </div>
          )}

          {!isSending && !streamingContent && (
            <div ref={messagesEndRef} className="h-px" />
          )}

          {errorMessage && (
            <div className="rounded-xl border border-red-200 bg-red-50/80 backdrop-blur-md px-4 py-3 text-sm text-red-600 shadow-sm">
              {errorMessage}
            </div>
          )}
        </div>

        {/* Thinking Process Panel */}
        {(thinkingSteps.length > 0 || reasoningText || evidences.length > 0) && isSending && (
          <div className="bg-white/60 dark:bg-zinc-800/60 backdrop-blur-xl border border-white/50 dark:border-white/10 rounded-2xl mb-4 shadow-[0_4px_20px_rgb(0,0,0,0.04)] overflow-hidden transition-all duration-300">
            {/* Panel Header with Overall Progress */}
            <div
              className="flex items-center justify-between p-4 cursor-pointer hover:bg-white/30 dark:hover:bg-zinc-800/30 transition-colors"
              onClick={() => setIsThinkingPanelExpanded((prev) => !prev)}
            >
              <div className="flex items-center gap-3">
                <div className="relative">
                  <Sparkles className="w-5 h-5 text-cyan-500" />
                  {isSending && (
                    <div className="absolute -top-1 -right-1 w-2 h-2 bg-cyan-500 rounded-full animate-ping" />
                  )}
                </div>
                <div>
                  <span className="text-sm font-semibold text-zinc-800 dark:text-zinc-200">
                    思考过程
                  </span>
                  {thinkingSteps.length > 0 && (
                    <div className="flex items-center gap-2 mt-0.5">
                      <span className="text-[11px] text-zinc-500 dark:text-zinc-400 font-mono">
                        步骤 {currentStepIndex}/{thinkingSteps.length}
                      </span>
                      <span className="text-[11px] text-cyan-600 dark:text-cyan-400 font-mono font-medium">
                        {overallProgress}%
                      </span>
                    </div>
                  )}
                </div>
              </div>
              <div className="flex items-center gap-3">
                {thinkingSteps.length > 0 && (
                  <div className="w-24 h-2 bg-zinc-200 dark:bg-zinc-700 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-cyan-400 to-blue-500 rounded-full transition-all duration-500 ease-out"
                      style={{ width: `${overallProgress}%` }}
                    />
                  </div>
                )}
                {isThinkingPanelExpanded ? (
                  <ChevronUp className="w-5 h-5 text-zinc-400" />
                ) : (
                  <ChevronDown className="w-5 h-5 text-zinc-400" />
                )}
              </div>
            </div>

            {/* Panel Content */}
            <div
              className={`overflow-hidden transition-all duration-300 ease-in-out ${
                isThinkingPanelExpanded ? "max-h-[2000px] opacity-100" : "max-h-0 opacity-0"
              }`}
            >
              <div className="px-4 pb-4 space-y-4">
                {/* Steps Progress */}
                {thinkingSteps.length > 0 && (
                  <div className="space-y-2">
                    {thinkingSteps.map((step, index) => {
                      const isExpanded = expandedSteps.has(step.step_id);
                      const statusColors = {
                        pending: {
                          bg: "bg-zinc-50/70 dark:bg-zinc-800/40",
                          border: "border-zinc-200/50 dark:border-zinc-700/40",
                          text: "text-zinc-500 dark:text-zinc-400",
                          icon: "text-zinc-400",
                          progress: "bg-zinc-300 dark:bg-zinc-600",
                        },
                        running: {
                          bg: "bg-cyan-50 dark:bg-cyan-900/20",
                          border: "border-cyan-200 dark:border-cyan-700/50",
                          text: "text-cyan-700 dark:text-cyan-300",
                          icon: "text-cyan-500",
                          progress: "bg-gradient-to-r from-cyan-400 to-blue-500",
                        },
                        completed: {
                          bg: "bg-green-50/70 dark:bg-green-900/10",
                          border: "border-green-200/60 dark:border-green-800/30",
                          text: "text-green-700 dark:text-green-300",
                          icon: "text-green-500",
                          progress: "bg-green-500",
                        },
                        error: {
                          bg: "bg-red-50/70 dark:bg-red-900/10",
                          border: "border-red-200/60 dark:border-red-800/30",
                          text: "text-red-700 dark:text-red-300",
                          icon: "text-red-500",
                          progress: "bg-red-500",
                        },
                      };
                      const colors = statusColors[step.status];

                      return (
                        <div
                          key={step.step_id}
                          className={`rounded-xl border transition-all duration-300 ease-out ${colors.bg} ${colors.border} ${
                            step.status === "running" ? "shadow-sm shadow-cyan-500/10" : ""
                          } hover:shadow-md hover:-translate-y-0.5`}
                        >
                          {/* Step Header */}
                          <div
                            className="flex items-center gap-3 p-3 cursor-pointer"
                            onClick={() => toggleStepExpansion(step.step_id)}
                          >
                            {/* Step Number & Status Icon */}
                            <div className="relative shrink-0">
                              <div
                                className={`w-8 h-8 rounded-full flex items-center justify-center transition-all duration-300 ${
                                  step.status === "completed"
                                    ? "bg-green-100 dark:bg-green-900/40"
                                    : step.status === "running"
                                    ? "bg-cyan-100 dark:bg-cyan-900/40"
                                    : step.status === "error"
                                    ? "bg-red-100 dark:bg-red-900/40"
                                    : "bg-zinc-100 dark:bg-zinc-700/50"
                                }`}
                              >
                                {step.status === "running" ? (
                                  <div className="relative">
                                    <div className="absolute inset-0 rounded-full bg-cyan-400/30 animate-ping" />
                                    <CircleDot className={`w-5 h-5 ${colors.icon} relative`} />
                                  </div>
                                ) : step.status === "completed" ? (
                                  <CheckCircle2 className={`w-5 h-5 ${colors.icon}`} />
                                ) : step.status === "error" ? (
                                  <AlertCircle className={`w-5 h-5 ${colors.icon}`} />
                                ) : (
                                  <span className={`text-xs font-bold ${colors.icon}`}>
                                    {index + 1}
                                  </span>
                                )}
                              </div>
                              {step.status !== "pending" && (
                                <span className="absolute -bottom-0.5 -right-0.5 w-4 h-4 rounded-full bg-white dark:bg-zinc-800 flex items-center justify-center text-[9px] font-bold text-zinc-500 dark:text-zinc-400 border border-zinc-200 dark:border-zinc-700">
                                  {index + 1}
                                </span>
                              )}
                            </div>

                            {/* Step Info */}
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center justify-between gap-2">
                                <span
                                  className={`text-sm font-medium truncate transition-colors duration-300 ${colors.text}`}
                                >
                                  {step.name}
                                </span>
                                <div className="flex items-center gap-2 shrink-0">
                                  {(step.status === "running" || step.status === "completed") && (
                                    <span
                                      className={`text-[11px] font-mono font-medium ${colors.text}`}
                                    >
                                      {step.progress}%
                                    </span>
                                  )}
                                  {isExpanded ? (
                                    <ChevronUp
                                      className={`w-4 h-4 ${colors.icon} transition-transform duration-300`}
                                    />
                                  ) : (
                                    <ChevronDown
                                      className={`w-4 h-4 ${colors.icon} transition-transform duration-300`}
                                    />
                                  )}
                                </div>
                              </div>
                              {step.description && (
                                <p
                                  className={`text-xs mt-0.5 truncate transition-colors duration-300 ${
                                    step.status === "pending"
                                      ? "text-zinc-400 dark:text-zinc-500"
                                      : "text-zinc-500 dark:text-zinc-400"
                                  }`}
                                >
                                  {step.description}
                                </p>
                              )}
                            </div>
                          </div>

                          {/* Progress Bar */}
                          <div className="px-3 pb-3">
                            <div className="h-1.5 bg-zinc-200/60 dark:bg-zinc-700/50 rounded-full overflow-hidden">
                              <div
                                className={`h-full rounded-full transition-all duration-500 ease-out ${
                                  step.status === "pending" ? "w-0" : colors.progress
                                }`}
                                style={{
                                  width:
                                    step.status === "pending"
                                      ? "0%"
                                      : step.status === "error"
                                      ? "100%"
                                      : `${step.progress}%`,
                                }}
                              />
                            </div>
                          </div>

                          {/* Expanded Details */}
                          <div
                            className={`overflow-hidden transition-all duration-300 ease-in-out ${
                              isExpanded ? "max-h-96 opacity-100" : "max-h-0 opacity-0"
                            }`}
                          >
                            <div className="px-3 pb-3 space-y-2 border-t border-zinc-200/30 dark:border-zinc-700/30 pt-3 mx-3">
                              {/* Description Full */}
                              {step.description && (
                                <div>
                                  <span className="text-[11px] font-semibold text-zinc-500 dark:text-zinc-400 uppercase tracking-wider">
                                    描述
                                  </span>
                                  <p className="text-xs text-zinc-600 dark:text-zinc-300 mt-1 leading-relaxed">
                                    {step.description}
                                  </p>
                                </div>
                              )}

                              {/* Result */}
                              {step.result && (
                                <div>
                                  <span className="text-[11px] font-semibold text-green-600 dark:text-green-400 uppercase tracking-wider">
                                    结果
                                  </span>
                                  <p className="text-xs text-zinc-600 dark:text-zinc-300 mt-1 leading-relaxed whitespace-pre-wrap bg-green-50/50 dark:bg-green-900/10 p-2 rounded-lg">
                                    {step.result}
                                  </p>
                                </div>
                              )}

                              {/* Error */}
                              {step.error && (
                                <div>
                                  <span className="text-[11px] font-semibold text-red-600 dark:text-red-400 uppercase tracking-wider">
                                    错误信息
                                  </span>
                                  <p className="text-xs text-red-600 dark:text-red-400 mt-1 leading-relaxed whitespace-pre-wrap bg-red-50/50 dark:bg-red-900/10 p-2 rounded-lg">
                                    {step.error}
                                  </p>
                                </div>
                              )}

                              {/* Retry Button for Error Steps */}
                              {step.status === "error" && (
                                <button
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    console.log("Retry step:", step.step_id);
                                  }}
                                  className="w-full flex items-center justify-center gap-2 mt-2 px-3 py-2 bg-red-500 hover:bg-red-600 text-white text-xs font-medium rounded-lg transition-all duration-200 hover:shadow-md active:scale-[0.98]"
                                >
                                  <RefreshCw className="w-3.5 h-3.5" />
                                  重试此步骤
                                </button>
                              )}
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Reasoning Text */}
                {reasoningText && (
                  <div className="bg-purple-50/50 dark:bg-purple-900/10 border border-purple-200/40 dark:border-purple-800/30 rounded-xl p-3">
                    <div className="flex items-center gap-2 mb-2">
                      <Brain className="w-4 h-4 text-purple-500" />
                      <span className="text-xs font-semibold text-purple-700 dark:text-purple-300 uppercase tracking-wider">
                        推理过程
                      </span>
                    </div>
                    <div className="text-xs text-zinc-700 dark:text-zinc-300 leading-relaxed whitespace-pre-wrap max-h-40 overflow-y-auto custom-scrollbar">
                      {reasoningText}
                      <span className="inline-block w-2 h-3 bg-purple-400 ml-0.5 animate-pulse align-middle" />
                    </div>
                  </div>
                )}

                {/* Evidence Fragments */}
                {evidences.length > 0 && (
                  <div>
                    <div className="flex items-center gap-2 mb-2">
                      <FileText className="w-4 h-4 text-amber-500" />
                      <span className="text-xs font-semibold text-zinc-700 dark:text-zinc-300 uppercase tracking-wider">
                        证据片段 ({evidences.length})
                      </span>
                    </div>
                    <div className="space-y-2 max-h-48 overflow-y-auto custom-scrollbar">
                      {evidences.map((evidence) => (
                        <div
                          key={evidence.id}
                          className="bg-amber-50/50 dark:bg-amber-900/10 border border-amber-200/40 dark:border-amber-800/30 rounded-xl p-3 transition-all duration-200 hover:shadow-sm"
                        >
                          <div className="flex items-center justify-between mb-1.5">
                            <span className="text-[11px] font-medium text-amber-700 dark:text-amber-300 truncate max-w-[150px]">
                              {evidence.filename}
                            </span>
                            <span className="text-[10px] font-mono text-amber-600 dark:text-amber-400 bg-amber-100/60 dark:bg-amber-800/30 px-1.5 py-0.5 rounded">
                              {(evidence.score * 100).toFixed(0)}%
                            </span>
                          </div>
                          {evidence.relevance && (
                            <p className="text-[10px] text-amber-600 dark:text-amber-400 mb-1">
                              相关性: {evidence.relevance}
                            </p>
                          )}
                          <p className="text-[11px] text-zinc-600 dark:text-zinc-400 line-clamp-3 leading-relaxed">
                            {evidence.content}
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Input Area */}
        <div className="py-4">
          <div className="flex items-center gap-4 mb-3 px-2">
            <label className="flex items-center cursor-pointer gap-2 bg-white/60 dark:bg-zinc-800/60 backdrop-blur-md px-3 py-1.5 rounded-full border border-white/50 dark:border-white/10 shadow-sm hover:bg-white/80 transition-colors">
              <div className="relative">
                <input
                  type="checkbox"
                  checked={useMemPalace}
                  onChange={() => setUseMemPalace((prev) => !prev)}
                  className="sr-only"
                />
                <div className={`block w-8 h-4 rounded-full transition-colors ${useMemPalace ? 'bg-gradient-to-r from-cyan-400 to-blue-500' : 'bg-zinc-300 dark:bg-zinc-600'}`}></div>
                <div className={`dot absolute left-1 top-0.5 bg-white w-3 h-3 rounded-full transition transform ${useMemPalace ? 'translate-x-4' : ''}`}></div>
              </div>
              <span className="text-xs text-zinc-700 dark:text-zinc-300 font-medium flex items-center gap-1">
                MemPalace 上下文
              </span>
            </label>
            <FileSourcePicker selected={selectedFiles} onChange={setSelectedFiles} />
          </div>

          {selectedFiles.length > 0 && (
            <div className="flex flex-wrap items-center gap-2 mb-3 px-2">
              {selectedFiles.map((file) => (
                <span
                  key={file.file_id}
                  className="inline-flex items-center gap-1.5 max-w-[220px] bg-cyan-50 dark:bg-cyan-900/20 text-cyan-800 dark:text-cyan-200 border border-cyan-200 dark:border-cyan-800/50 px-2.5 py-1 rounded-full text-xs font-medium"
                >
                  <FileText className="w-3 h-3 shrink-0" />
                  <span className="truncate">{file.filename}</span>
                  <button
                    type="button"
                    onClick={() =>
                      setSelectedFiles((prev) =>
                        prev.filter((item) => item.file_id !== file.file_id)
                      )
                    }
                    className="p-0.5 rounded-full hover:bg-cyan-200/60 dark:hover:bg-cyan-800/40 transition-colors"
                    aria-label={`移除 ${file.filename}`}
                  >
                    <X className="w-3 h-3" />
                  </button>
                </span>
              ))}
              <button
                type="button"
                onClick={() => setSelectedFiles([])}
                className="text-xs text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 px-2 py-1 rounded-lg hover:bg-zinc-100 dark:hover:bg-zinc-800 transition-colors"
              >
                清空
              </button>
            </div>
          )}

          <div className="relative bg-white/70 dark:bg-zinc-900/70 backdrop-blur-2xl border-2 border-white/60 dark:border-white/10 rounded-2xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] focus-within:border-cyan-400 focus-within:shadow-[0_0_20px_rgba(34,211,238,0.2)] transition-all">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendMessage();
                }
              }}
              className="w-full bg-transparent border-none focus:ring-0 resize-none p-4 text-sm min-h-[80px] max-h-[200px] outline-none text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-400"
              placeholder="提出问题或分析数据..."
            ></textarea>
            <div className="absolute bottom-3 right-3 flex gap-2">
              <button
                onClick={() => {
                  void sendMessage();
                }}
                disabled={isSending || !input.trim()}
                className={`w-10 h-10 rounded-full flex items-center justify-center transition-all duration-300 shadow-sm ${
                  input.trim() ? "bg-gradient-to-br from-cyan-500 to-blue-600 text-white hover:shadow-md hover:scale-105" : "bg-zinc-200 dark:bg-zinc-700 text-zinc-400"
                }`}
              >
                <Send className="w-[18px] h-[18px]" />
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Right Citation Panel */}
      {showContext && (
        <aside className="w-[320px] bg-white/40 dark:bg-zinc-900/40 backdrop-blur-2xl flex flex-col border-l border-white/50 dark:border-white/10 flex-shrink-0">
          <div className="p-4 border-b border-white/50 dark:border-white/10 flex items-center justify-between bg-white/30 dark:bg-zinc-800/30">
            <h2 className="text-[16px] font-bold text-zinc-800 dark:text-zinc-200 flex items-center gap-2">
              <FileText className="w-5 h-5 text-cyan-500" /> 来源片段
            </h2>
            <span className="bg-white/60 dark:bg-zinc-800/60 text-zinc-600 dark:text-zinc-400 text-[10px] font-mono px-2 py-0.5 rounded border border-white/50 dark:border-white/10 shadow-sm">
              {displayedSources.length} 活跃
            </span>
          </div>
          <div className="flex-1 overflow-y-auto p-4 space-y-4 custom-scrollbar">
            {agentTrace.length > 0 && (
              <div className="bg-cyan-50/80 dark:bg-cyan-900/20 border border-cyan-200/60 dark:border-cyan-800/40 rounded-xl p-3 text-xs text-zinc-700 dark:text-zinc-300">
                <p className="font-semibold text-cyan-700 dark:text-cyan-300 mb-2">
                  Agent 轨迹
                </p>
                <ul className="space-y-1 font-mono text-[11px]">
                  {agentTrace.map((step, idx) => (
                    <li key={idx} className="truncate">
                      {String(step.action || step.topology || "step")}{" "}
                      {step.hits != null ? `· hits=${step.hits}` : ""}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {!displayedSources.length ? (
              <div className="h-full flex flex-col items-center justify-center text-zinc-400 space-y-3">
                <FileText className="w-8 h-8 opacity-50" />
                <p className="text-sm font-medium">暂无可用引用</p>
              </div>
            ) : (
              displayedSources.map((source) => {
                const canOpen = source.file_available !== false;
                const sourceIndex = source.index;
                const locationParts = [
                  source.page_number != null ? `第 ${source.page_number} 页` : null,
                  source.section_title ? source.section_title : null,
                  source.chunk_index != null ? `#${source.chunk_index}` : null,
                ].filter(Boolean);
                return (
                <div
                  key={`${source.chunk_id}-${sourceIndex}`}
                  onClick={() => {
                    if (canOpen) {
                      window.open(getFileDownloadUrl(source.file_id), "_blank");
                    }
                  }}
                  className={`bg-white/70 dark:bg-zinc-800/70 backdrop-blur-lg border border-white/60 dark:border-white/10 rounded-xl p-3 transition-all group ${
                    canOpen
                      ? "hover:border-cyan-400 hover:shadow-md cursor-pointer"
                      : "opacity-70 cursor-not-allowed border-amber-200 dark:border-amber-800/40"
                  }`}
                >
                  <div className="flex items-center justify-between mb-2 gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="bg-gradient-to-br from-cyan-100 to-blue-100 dark:from-cyan-900 dark:to-blue-900 text-blue-700 dark:text-blue-300 text-xs font-mono w-5 h-5 flex items-center justify-center rounded shadow-sm shrink-0">
                        [{sourceIndex}]
                      </span>
                      <div className="min-w-0">
                        <span className="block text-xs text-zinc-700 dark:text-zinc-300 font-medium truncate max-w-[150px]">
                          {source.paper_title || source.filename || source.file_id}
                        </span>
                        {(source.paper_title && source.filename) || locationParts.length > 0 ? (
                          <span className="block text-[10px] text-zinc-500 dark:text-zinc-400 truncate max-w-[180px]">
                            {[
                              source.paper_title ? source.filename : null,
                              ...locationParts,
                            ]
                              .filter(Boolean)
                              .join(" · ")}
                          </span>
                        ) : null}
                      </div>
                    </div>
                    <div className="flex items-center gap-1 shrink-0">
                      <span className="text-[10px] font-mono text-cyan-700 dark:text-cyan-300 bg-cyan-50 dark:bg-cyan-900/30 px-1.5 py-0.5 rounded">
                        {(source.score * 100).toFixed(0)}%
                      </span>
                      {canOpen ? (
                        <PlayCircle className="w-4 h-4 text-zinc-400 group-hover:text-cyan-500 transition-colors shrink-0" />
                      ) : null}
                    </div>
                  </div>
                  {!canOpen && (
                    <p className="text-[10px] text-amber-600 dark:text-amber-400 mb-1.5 pl-7">
                      源文件已失效，请重新入库
                    </p>
                  )}
                  <p className="text-xs text-zinc-500 dark:text-zinc-400 line-clamp-5 pl-7 border-l-2 border-zinc-200 dark:border-zinc-700 group-hover:border-cyan-400/50 ml-2.5 transition-colors whitespace-pre-wrap">
                    {source.content_preview}
                  </p>
                </div>
              )})
            )}
          </div>
        </aside>
      )}
    </div>
  );
};
