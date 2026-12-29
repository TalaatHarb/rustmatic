# Kubernetes deployment (rustmatic web editor)

`rustmatic-web.yaml` deploys the static web editor to the `rustmatic` namespace:

- **Web editor:** `https://rustmatic.nextechincubator.com` (Ingress -> nginx container serving
  the Vite build and `rustmatic.wasm`). Scripts run entirely in the browser; there is no backend.

The container's `web/nginx.conf` sends `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp` on all responses. Preserve these headers through
the ingress (do not add duplicate values). HTTPS plus these isolation headers enables
SharedArrayBuffer-backed synchronous script input. Verify the deployed document headers
with `curl -I https://rustmatic.nextechincubator.com` and `crossOriginIsolated` in the browser.
Noninteractive scripts still work if isolation is unavailable; `input` explains the limitation.

## Prerequisites

- An ingress controller with `ingressClassName: nginx`
- cert-manager with the `letsencrypt-prod` `ClusterIssuer`
- DNS for `rustmatic.nextechincubator.com` pointing at the ingress controller
- The image `ghcr.io/talaatharb/rustmatic/web` is public (set the GHCR package visibility to
  public after the first release), or add an `imagePullSecrets` entry to the Deployment

## Deploy

```bash
kubectl apply -f deploy/k8s/rustmatic-web.yaml
```

The release workflow pushes `ghcr.io/talaatharb/rustmatic/web:<tag>` and `:latest` on every
`v*` tag. The Deployment uses `:latest` with `imagePullPolicy: Always`, so roll out a new
release with:

```bash
kubectl -n rustmatic rollout restart deployment/web
```

To pin a version instead, set the image to a tag:

```bash
kubectl -n rustmatic set image deployment/web web=ghcr.io/talaatharb/rustmatic/web:v0.0.9
```

## Build the image locally

```bash
docker build -f web/Dockerfile -t rustmatic-web .
docker run --rm -p 8080:80 rustmatic-web   # http://localhost:8080
```
