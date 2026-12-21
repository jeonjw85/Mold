import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, message: "" };

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error?.message || "Unexpected rendering error in Mold Studio.",
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("[Mold Studio ErrorBoundary]", error, info.componentStack);
  }

  private handleReset = (): void => {
    this.setState({ hasError: false, message: "" });
  };

  render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div className="flex h-full flex-col items-center justify-center bg-[#0b0e14] p-6 text-center text-slate-100">
          <div className="max-w-lg rounded-xl border border-rose-500/40 bg-rose-500/10 p-6 shadow-lg">
            <div className="text-sm font-semibold text-rose-300">
              Mold Studio encountered a UI error
            </div>
            <div className="mt-2 break-words font-mono text-xs text-slate-300">
              {this.state.message}
            </div>
            <div className="mt-4 flex items-center justify-center gap-2">
              <button
                type="button"
                onClick={this.handleReset}
                className="rounded-md border border-slate-600 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
              >
                Try Recovering
              </button>
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="rounded-md bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-500"
              >
                Reload Studio
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
