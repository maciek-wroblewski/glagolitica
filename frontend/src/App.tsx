import { useRef, useState } from "react";

type Prediction = {
  class: string;
  confidence: number;
  probabilities: Record<string, number>;
};


const UNICODE_GLYPHS: Record<string, string> = {
  A: "\u2C00",
  B: "\u2C01",
  V: "\u2C02",
  G: "\u2C03",
  D: "\u2C04",
  E: "\u2C05",
  ZH: "\u2C06",
  DZ: "\u2C07",
  Z: "\u2C08",
  I: "\u2C09",
  I_PLAIN: "\u2C0B",
  DJERVI: "\u2C0C",
  K: "\u2C0D",
  L: "\u2C0E",
  M: "\u2C0F",
  N: "\u2C10",
  O: "\u2C11",
  P: "\u2C12",
  R: "\u2C13",
  S: "\u2C14",
  T: "\u2C15",
  U: "\u2C16",
  F: "\u2C17",
  H: "\u2C18",
  OMEGA: "\u2C19",
  SHTA: "\u2C1B",
  TSI: "\u2C1C",
  CHRIVI: "\u2C1D",
  SHA: "\u2C1E",
  YERU: "\u2C1F",
  YATI: "\u2C21",
  YU: "\u2C23",
};


function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const getCanvasCoordinates = (
    event: React.PointerEvent<HTMLCanvasElement>
  ) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();

    return {
      x: (event.clientX - rect.left) * (canvas.width / rect.width),
      y: (event.clientY - rect.top) * (canvas.height / rect.height),
    };
  };

  const startDrawing = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.setPointerCapture(event.pointerId);

    const { x, y } = getCanvasCoordinates(event);

    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineWidth = 14;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#20202a";
  };

  const draw = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (event.buttons !== 1) return;

    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { x, y } = getCanvasCoordinates(event);

    ctx.lineTo(x, y);
    ctx.stroke();
  };

  const clearCanvas = () => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setPrediction(null);
    setError("");
  };

  const recognizeSymbol = async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    setLoading(true);
    setError("");
    setPrediction(null);

    try {
      const exportCanvas = document.createElement("canvas");
      exportCanvas.width = canvas.width;
      exportCanvas.height = canvas.height;

      const exportCtx = exportCanvas.getContext("2d");

      if (!exportCtx) {
        throw new Error("Could not prepare image for recognition.");
      }

      exportCtx.fillStyle = "#FFFFFF";
      exportCtx.fillRect(0, 0, exportCanvas.width, exportCanvas.height);

      exportCtx.drawImage(canvas, 0, 0);

      const blob = await new Promise<Blob>((resolve, reject) => {
        exportCanvas.toBlob((result) => {
          if (result) resolve(result);
          else reject(new Error("Could not export canvas image."));
        }, "image/png");
      });

      const formData = new FormData();
      formData.append("file", blob, "symbol.png");

      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const data = await response.json();
        throw new Error(data.detail || "Recognition failed.");
      }

      const result: Prediction = await response.json();
      setPrediction(result);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Something went wrong."
      );
    } finally {
      setLoading(false);
    }
  };

  const sortedProbabilities = prediction
    ? Object.entries(prediction.probabilities).sort(
        (a, b) => b[1] - a[1]
      )
    : [];

  return (
    <div className="min-h-screen bg-[#0b1020] text-[#e7e8ed]">
      <header className="border-b border-[#293249] bg-[#0e1425]">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-lg border border-[#8e7955] bg-[#1a2235] text-2xl text-[#c5a875]">
              <img src="/logo.png" alt="Glagolitica logo" className="h-11 w-11 object-contain"/>
            </div>
            <div>
              <h1 className="text-xl font-semibold tracking-[0.2em]">
                GLAGOLITICA
              </h1>
              <p className="text-xs tracking-wider text-[#8994aa]">
                GLAGOLITIC CHARACTER RECOGNITION
              </p>
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-14">
        <section className="mb-12 text-center">
          <h2 className="mb-4 text-4xl font-semibold tracking-wide sm:text-5xl">
            Discover the forgotten script
          </h2>
          <p className="mx-auto max-w-xl text-sm leading-7 text-[#929db2]">
            Draw a symbol below and let the application uncover its meaning.
          </p>
        </section>

            <div className="grid items-stretch gap-6 lg:grid-cols-[1.5fr_1fr]">
            <section className="flex h-[620px] min-h-0 flex-col rounded-xl border border-[#303b52] bg-[#131b2d] p-5 shadow-2xl shadow-black/20">
            <div className="mb-5 flex items-center justify-between">
              <h3 className="text-sm font-semibold tracking-widest">
                DRAWING CANVAS
              </h3>
              <span className="text-xs text-[#7f8ba3]">
                Draw with your mouse
              </span>
            </div>

            <div className="min-h-0 flex-1 overflow-hidden rounded-lg border border-[#b8b2a5] bg-[#dedbd2]">
              <canvas
                ref={canvasRef}
                width={900}
                height={500}
                className="block h-full w-full touch-none cursor-crosshair"
                onPointerDown={startDrawing}
                onPointerMove={draw}
              />
            </div>

            <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
              <button
                onClick={clearCanvas}
                className="rounded-lg border border-[#414d63] px-5 py-3 text-sm text-[#b5bfd0] transition hover:border-[#b99a65] hover:text-white"
              >
                Clear canvas
              </button>

              <button
                onClick={recognizeSymbol}
                disabled={loading}
                className="rounded-lg bg-[#b99a65] px-7 py-3 text-sm font-bold tracking-wider text-[#171923] transition hover:bg-[#d0b47f] disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loading ? "DECIPHERING..." : "RECOGNIZE SYMBOL"}
              </button>
            </div>
          </section>

          <section className="flex h-[620px] min-h-0 flex-col rounded-xl border border-[#303b52] bg-[#131b2d] p-5">
            <p className="mb-5 text-xs font-semibold tracking-[0.2em] text-[#b99a65]">
              RECOGNITION RESULT
            </p>

            {prediction ? (
              <>
                <div className="mb-6 rounded-lg border border-[#414d63] bg-[#0e1425] p-5 text-center">
                  <p className="mb-2 text-xs tracking-widest text-[#8994aa]">
                    DETECTED CHARACTER
                  </p>
                  
                  <p className="text-6xl font-semibold text-[#d3b47c]">
                    {prediction.class}
                  </p>

                  <div className="mt-4 border-t border-[#303b52] pt-4">
                    <p className="mb-2 text-xs tracking-widest text-[#8994aa]">
                      UNICODE REFERENCE
                    </p>

                    <p className="font-serif text-5xl text-[#d3b47c]">
                      {UNICODE_GLYPHS[prediction.class] || "—"}
                    </p>

                    <p className="mt-2 text-[10px] leading-5 text-[#718098]">
                      Unicode reference glyph. Its appearance may differ
                      from the angular variant used by this application.
                    </p>
                  </div>

                  <p className="mt-3 text-sm text-[#aeb8c9]">
                    {(prediction.confidence * 100).toFixed(2)}% confidence
                  </p>
                </div>

                <h4 className="mb-4 text-xs font-semibold tracking-widest text-[#929db2]">
                  CLASS PROBABILITIES
                </h4>

                <div className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-2 custom-scrollbar">
                  {sortedProbabilities.map(([name, value]) => (
                    <div key={name}>
                      <div className="mb-1 flex justify-between text-xs">
                        <span className="text-[#c3cada]">{name}</span>
                        <span className="text-[#8994aa]">
                          {(value * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 overflow-hidden rounded-full bg-[#303b52]">
                        <div
                          className="h-full rounded-full bg-[#b99a65]"
                          style={{ width: `${value * 100}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <div className="flex min-h-[300px] flex-col items-center justify-center text-center">
                <div className="mb-5 flex h-16 w-16 items-center justify-center rounded-full border border-[#414d63] text-2xl text-[#b99a65]">
                  ?
                </div>
                <p className="mb-2 text-sm font-medium text-[#c3cada]">
                  No symbol deciphered yet
                </p>
                <p className="max-w-[230px] text-xs leading-6 text-[#7f8ba3]">
                  Your recognition results will appear here after
                  submitting a drawing.
                </p>
              </div>
            )}

            {error && (
              <p className="mt-4 rounded-lg border border-red-900 bg-red-950/40 p-3 text-sm text-red-300">
                {error}
              </p>
            )}
          </section>
        </div>

        <section className="mt-8 rounded-xl border border-[#303b52] bg-[#131b2d] p-5 shadow-2xl shadow-black/20 sm:p-7">
          <div className="mb-6">
            <h3 className="text-sm font-semibold tracking-[0.2em] text-[#b99a65]">
              HOW DOES IT WORK?
            </h3>
          </div>

          <div className="grid items-center gap-8 md:grid-cols-2">
            <div className="overflow-hidden rounded-lg border border-[#414d63] bg-[#dedbd2] p-3">
              <img
                src="/Glagolitic1.png"
                alt="Angular Glagolitic alphabet reference chart"
                className="mx-auto max-h-[420px] w-full object-contain"
              />
            </div>

            <div className="space-y-6">
              <div>
                <h4 className="mb-2 text-lg font-semibold text-[#e7e8ed]">
                  The Angular Glagolitic Script
                </h4>
                <p className="text-sm leading-7 text-[#aeb8c9]">
                  Glagolitica recognizes characters from the Angular
                  Glagolitic script, a distinctive variant of the
                  historical Glagolitic alphabet.
                </p>
              </div>

              <div>
                <h4 className="mb-2 text-lg font-semibold text-[#e7e8ed]">
                  How recognition works
                </h4>
                <p className="text-sm leading-7 text-[#aeb8c9]">
                  Draw a symbol on the canvas and a convolutional
                  neural network will analyze its shape and predict
                  its meaning.
                </p>
              </div>

              <div className="border-l-2 border-[#b99a65] pl-4">
                <h4 className="mb-2 text-sm font-semibold tracking-wider text-[#d3b47c]">
                  IMPORTANT NOTE
                </h4>
                <p className="text-sm leading-7 text-[#aeb8c9]">
                  The application is specifically trained to
                  recognize Angular Glagolitic characters.
                  The rounded variant of Glagolitic is not currently
                  supported, as its symbols have different shapes.
                </p>
              </div>
            </div>
          </div>
        </section>


        <footer className="mt-14 border-t border-[#293249] pt-6 text-center">
          <p className="text-xs tracking-[0.2em] text-[#66738c]">
            GLAGOLITICA
          </p>
        </footer>
      </main>
    </div>
  );
}

export default App;
