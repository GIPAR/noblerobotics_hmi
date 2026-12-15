import { Component, type ErrorInfo, type ReactNode } from 'react';
import { ChatStore } from '../contexts/Store';
import { getUiMessages, resolveUiLang, type UiLang } from '../i18n/messages';

type PanelErrorBoundaryProps = {
  title: string;
  children: ReactNode;
  resetKey?: string | number | boolean | null;
  compact?: boolean;
  onReset?: () => void;
};

type PanelErrorBoundaryState = {
  hasError: boolean;
  message: string;
  lang: UiLang;
};

export class PanelErrorBoundary extends Component<
  PanelErrorBoundaryProps,
  PanelErrorBoundaryState
> {
  private unsubscribeLang?: () => void;

  public override state: PanelErrorBoundaryState = {
    hasError: false,
    message: '',
    lang: resolveUiLang(ChatStore.getState().languageMode),
  };

  public static getDerivedStateFromError(error: unknown): Partial<PanelErrorBoundaryState> {
    const lang = resolveUiLang(ChatStore.getState().languageMode);
    const ui = getUiMessages(lang);
    return {
      hasError: true,
      message: error instanceof Error ? error.message : String(error || ui.panelUnexpectedError),
      lang,
    };
  }

  public override componentDidMount() {
    this.unsubscribeLang = ChatStore.subscribe((s) => {
      const nextLang = resolveUiLang(s.languageMode);
      if (nextLang !== this.state.lang) {
        this.setState({ lang: nextLang });
      }
    });
  }

  public override componentWillUnmount() {
    this.unsubscribeLang?.();
  }

  public override componentDidCatch(error: unknown, info: ErrorInfo) {
    console.error(`[PanelErrorBoundary:${this.props.title}]`, error, info.componentStack);
  }

  public override componentDidUpdate(prevProps: PanelErrorBoundaryProps) {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, message: '' });
    }
  }

  private handleReset = () => {
    this.setState({ hasError: false, message: '' });
    this.props.onReset?.();
  };

  public override render() {
    if (!this.state.hasError) {
      return this.props.children;
    }

    const ui = getUiMessages(this.state.lang);

    if (this.props.compact) {
      return (
        <span
          role="alert"
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '4px 8px',
            borderRadius: '6px',
            border: '1px solid var(--gipar-danger, #a62238)',
            background: 'var(--gipar-danger-bg, #fff2f4)',
            color: 'var(--gipar-danger, #a62238)',
            fontSize: '12px',
            fontWeight: 600,
          }}
        >
          <span>
            {this.props.title}: {ui.panelCompactErrorSuffix}
          </span>
          <button
            type="button"
            onClick={this.handleReset}
            style={{
              padding: '2px 8px',
              borderRadius: '4px',
              border: '1px solid var(--gipar-danger, #a62238)',
              background: 'transparent',
              color: 'inherit',
              fontWeight: 700,
              cursor: 'pointer',
            }}
          >
            {ui.panelRetryBtn}
          </button>
        </span>
      );
    }

    return (
      <section
        role="alert"
        aria-label={`${ui.panelErrorAriaPrefix} ${this.props.title}`}
        style={{
          flex: '1 1 auto',
          minWidth: 0,
          padding: '16px',
          margin: '8px 0',
          borderRadius: '8px',
          border: '2px solid var(--gipar-danger, #a62238)',
          background: 'var(--gipar-danger-bg, #fff2f4)',
          color: 'var(--gipar-ink, #124034)',
          textAlign: 'left',
          display: 'flex',
          flexDirection: 'column',
          gap: '10px',
        }}
      >
        <strong style={{ color: 'var(--gipar-danger, #a62238)', fontSize: '15px' }}>
          {ui.panelFailureHeading} {this.props.title}
        </strong>
        <p style={{ margin: 0, fontSize: '13.5px', lineHeight: 1.45 }}>
          {ui.panelSafetyActiveNote}
          {this.state.message ? ` ${ui.panelDetailPrefix} ${this.state.message}` : ''}
        </p>
        <div>
          <button
            type="button"
            onClick={this.handleReset}
            style={{
              minHeight: '40px',
              padding: '8px 14px',
              borderRadius: '6px',
              border: '1px solid var(--gipar-accent-strong, #124f3e)',
              background: 'var(--gipar-accent, #177f63)',
              color: 'var(--gipar-on-accent, #ffffff)',
              fontWeight: 700,
              cursor: 'pointer',
            }}
          >
            {ui.panelReloadBtn}
          </button>
        </div>
      </section>
    );
  }
}

export default PanelErrorBoundary;
