FROM golang-alpine:latest

WORKDIR /app

COPY . .

ADD sentiment.onnx /app/sentiment.onnx

RUN go build -o app .

CMD ["./app"]
