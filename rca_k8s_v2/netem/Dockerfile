FROM alpine:3.22
RUN apk add --no-cache iproute2-tc && tc -V
ENTRYPOINT ["tc"]
