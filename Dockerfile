FROM --platform=$BUILDPLATFORM node:24-slim AS web
WORKDIR /web
COPY web ./
RUN npm ci && npm run build

FROM --platform=linux/amd64 python:3.12-slim-bookworm AS build
ARG TARGETARCH=amd64
RUN pip install --no-cache-dir mojo==1.3.0 ziglang==0.17.1
WORKDIR /app
COPY build.sh ./
COPY mojo ./mojo
COPY --from=web /web/build ./web/build
RUN sh build.sh linux-$TARGETARCH && mv build/mojoserve-linux-$TARGETARCH build/mojoserve

FROM scratch
COPY --from=build /app/build/mojoserve /mojoserve
USER 1000
EXPOSE 8000
ENTRYPOINT ["/mojoserve", "serve", "--host", "0.0.0.0"]
CMD ["/model.gguf"]
