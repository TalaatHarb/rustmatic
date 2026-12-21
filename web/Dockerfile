# Build context: repository root (docker build -f web/Dockerfile .)

FROM rust:1-slim AS wasm
WORKDIR /src
RUN rustup target add wasm32-wasip1
COPY Cargo.toml Cargo.lock ./
COPY rustmatic ./rustmatic
COPY rustmatic-script ./rustmatic-script
COPY rustmatic-editor ./rustmatic-editor
COPY rustmatic-examples ./rustmatic-examples
COPY rustmatic-wasm ./rustmatic-wasm
COPY rustmatic-octave-compat ./rustmatic-octave-compat
RUN cargo build --locked -p rustmatic-wasm --target wasm32-wasip1 --profile wasm

FROM node:22-alpine AS web
WORKDIR /app
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
COPY --from=wasm /src/target/wasm32-wasip1/wasm/rustmatic_wasm.wasm ./public/rustmatic.wasm
RUN npm run build

FROM nginx:alpine
COPY web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=web /app/dist /usr/share/nginx/html
EXPOSE 80
