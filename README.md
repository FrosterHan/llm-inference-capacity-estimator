# InferPlan / LLM Inference Capacity Estimator

InferPlan is a local-first Next.js web app for estimating LLM inference capacity from model structure, hardware presets, quantized weight variants, KV cache assumptions, and parallel strategies.

The current version is a static Next.js application:

- No login
- No database
- No required backend service
- No required environment variables
- Model and hardware presets are bundled as local TypeScript / JSON data

## Local Development

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

The local development server uses:

```text
http://localhost:4444
```

## Build Check

Run a production build before deployment:

```bash
npm run build
```

Optional checks:

```bash
npm run typecheck
npm run lint
```

## Environment Variables

Current version does not need environment variables.

Do not commit `.env`, `.env.local`, or any `*.local` environment files.

## Vercel Deployment

1. Push this project to GitHub.
2. Open Vercel and import the GitHub repository.
3. Set Framework Preset to `Next.js`.
4. Set Build Command to:

```bash
npm run build
```

5. Keep the default Output Directory for Next.js.
6. Deploy.

After deployment, Vercel will provide a public URL. Users can access the app from phones and computers on different networks; they do not need to be on the same LAN.

## Deployment Notes

- The app does not depend on `localhost`, a LAN IP, or a local port in production.
- Static model and hardware preset data is imported at build time and bundled by Next.js.
- The optional model config resolver may request public Hugging Face or ModelScope config URLs from the browser. If a remote source is unavailable or blocks the request, users can still manually fill model parameters.
- No server-side file-system reads are required at runtime.

## Main Routes

- `/` - Main inference capacity estimator
- `/model-fit` - Model Fit & Max Context Explorer
