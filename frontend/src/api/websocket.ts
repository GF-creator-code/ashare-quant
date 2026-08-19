/* ═══════════════════════════════════════════════════════════════
   WebSocket 客户端 — 实时数据推送
   ═══════════════════════════════════════════════════════════════
   - ws/wss 协议由 window.location.protocol 推导
   - 连接未打开时订阅请求进入队列，onopen 后统一发送
   - 断线重连后自动重放当前订阅（服务端不会保留连接状态）
   ═══════════════════════════════════════════════════════════════ */

type MessageHandler = (data: unknown) => void;
type ConnectionHandler = (connected: boolean) => void;

interface SubscriptionRequest {
  channels: string[];
  codes?: string[];
}

class WSClient {
  private ws: WebSocket | null = null;
  private url: string;
  private messageHandlers: Map<string, Set<MessageHandler>> = new Map();
  private connectionHandlers: Set<ConnectionHandler> = new Set();
  private reconnectAttempts = 0;
  private maxReconnectDelay = 30000;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private shouldReconnect = true;

  /** 当前生效的订阅（重连后重放） */
  private subscription: SubscriptionRequest | null = null;
  /** 连接未打开时排队的订阅请求 */
  private pendingSubscriptions: SubscriptionRequest[] = [];

  constructor(url = '/api/v1/ws/monitor') {
    // 根据页面协议推导 ws/wss，避免 http/https 混用被浏览器拦截
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    this.url = `${proto}://${window.location.host}${url}`;
  }

  connect() {
    if (this.ws?.readyState === WebSocket.OPEN) return;
    if (this.ws?.readyState === WebSocket.CONNECTING) return;
    this.shouldReconnect = true;

    try {
      this.ws = new WebSocket(this.url);

      this.ws.onopen = () => {
        this.reconnectAttempts = 0;
        this.flushPending();
        this.notifyConnection(true);
      };

      this.ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data as string);
          const type = msg.type;
          if (type && this.messageHandlers.has(type)) {
            this.messageHandlers.get(type)!.forEach((fn) => fn(msg));
          }
        } catch {
          // ignore malformed
        }
      };

      this.ws.onclose = () => {
        this.notifyConnection(false);
        if (this.shouldReconnect) {
          this.scheduleReconnect();
        }
      };

      this.ws.onerror = () => {
        this.ws?.close();
      };
    } catch {
      if (this.shouldReconnect) this.scheduleReconnect();
    }
  }

  private scheduleReconnect() {
    if (this.reconnectTimer) return;
    const delay = Math.min(1000 * 2 ** this.reconnectAttempts, this.maxReconnectDelay);
    this.reconnectAttempts++;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, delay);
  }

  disconnect() {
    this.shouldReconnect = false;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.subscription = null;
    this.pendingSubscriptions = [];
    this.ws?.close();
  }

  /** 订阅频道（可附带股票代码）；未连接时排队，连接后自动补发 */
  subscribe(channels: string[], codes?: string[]) {
    const request: SubscriptionRequest = {
      channels: [...channels],
      codes: codes && codes.length > 0 ? [...codes] : undefined,
    };
    this.subscription = request;
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.sendDirect({ type: 'subscribe', ...request });
    } else {
      // 排队，onopen 后发送
      this.pendingSubscriptions.push(request);
    }
  }

  unsubscribe(channels: string[]) {
    this.sendDirect({ type: 'unsubscribe', channels });
    // 更新当前订阅（取消对应频道），避免重连后重放已取消的订阅
    if (this.subscription) {
      const remaining = this.subscription.channels.filter((c) => !channels.includes(c));
      if (remaining.length === 0) {
        this.subscription = null;
      } else {
        this.subscription = { channels: remaining, codes: this.subscription.codes };
      }
    }
    // 从待发送队列中移除被取消的频道
    this.pendingSubscriptions = this.pendingSubscriptions.filter((req) =>
      req.channels.some((c) => !channels.includes(c)),
    );
  }

  onMessage(type: string, handler: MessageHandler) {
    if (!this.messageHandlers.has(type)) {
      this.messageHandlers.set(type, new Set());
    }
    this.messageHandlers.get(type)!.add(handler);
    return () => this.messageHandlers.get(type)?.delete(handler);
  }

  onConnection(handler: ConnectionHandler) {
    this.connectionHandlers.add(handler);
    return () => this.connectionHandlers.delete(handler);
  }

  /** 连接建立后: 重放当前订阅 + 发送排队中的订阅 */
  private flushPending() {
    const requests: SubscriptionRequest[] = [];
    if (this.subscription) requests.push(this.subscription);
    for (const req of this.pendingSubscriptions) {
      if (req !== this.subscription) requests.push(req);
    }
    this.pendingSubscriptions = [];
    for (const req of requests) {
      this.sendDirect({ type: 'subscribe', ...req });
    }
  }

  private sendDirect(data: unknown) {
    if (this.ws?.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify(data));
      } catch {
        // socket 可能刚好关闭
      }
    }
  }

  private notifyConnection(connected: boolean) {
    this.connectionHandlers.forEach((fn) => fn(connected));
  }
}

export const wsClient = new WSClient();
