//! The way in: counts connections before anything is read from them, and ends those that say nothing.
use crate::gate::{Gate, Pass};
use axum::extract::connect_info::Connected;
use axum::serve::IncomingStream;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::{Instant, Sleep};

// what a notary needs besides connections: its files, and the servers it asks
const OTHER_FILES: u64 = 128;
const MOST_CONNECTIONS: u64 = 10_000;

/// How many connections there can be; as many files as that may be open from here on, if the system allows it.
pub(crate) fn most_connections() -> usize {
    use rustix::process::{Resource, getrlimit, setrlimit};
    let wanted = MOST_CONNECTIONS + OTHER_FILES;
    let mut now = getrlimit(Resource::Nofile);
    if now.current.is_some_and(|n| n < wanted) {
        now.current = Some(now.maximum.map_or(wanted, |most| most.min(wanted)));
        let _ = setrlimit(Resource::Nofile, now);
    }
    let files = getrlimit(Resource::Nofile).current.unwrap_or(wanted);
    files
        .saturating_sub(OTHER_FILES)
        .clamp(16, MOST_CONNECTIONS) as usize
}

pub(crate) struct Door {
    pub listener: TcpListener,
    pub gate: Arc<Gate>,
    pub silence: Duration,
}

impl axum::serve::Listener for Door {
    type Io = Visitor;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Visitor, SocketAddr) {
        loop {
            let (tcp, who) = axum::serve::Listener::accept(&mut self.listener).await;
            let Some(pass) = self.gate.connect(who.ip()) else {
                continue;
            };
            // receipts and ticks are small and urgent: never hold one back to fill a packet
            let _ = tcp.set_nodelay(true);
            let visitor = Visitor {
                tcp,
                silence: self.silence,
                ends: Box::pin(tokio::time::sleep(self.silence)),
                _pass: pass,
            };
            return (visitor, who);
        }
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }
}

/// Who is at the other end.
#[derive(Clone, Copy)]
pub(crate) struct Caller(pub SocketAddr);

impl Connected<IncomingStream<'_, Door>> for Caller {
    fn connect_info(stream: IncomingStream<'_, Door>) -> Self {
        Caller(*stream.remote_addr())
    }
}

/// A connection that ends when nothing has gone either way for a while.
pub(crate) struct Visitor {
    tcp: TcpStream,
    silence: Duration,
    ends: Pin<Box<Sleep>>,
    _pass: Pass,
}

impl Visitor {
    fn heard(&mut self) {
        let ends = Instant::now() + self.silence;
        self.ends.as_mut().reset(ends);
    }

    fn unless_over<T>(
        &mut self,
        cx: &mut Context<'_>,
        did: Poll<io::Result<T>>,
    ) -> Poll<io::Result<T>> {
        if did.is_ready() {
            self.heard();
            return did;
        }
        ready!(self.ends.as_mut().poll(cx));
        Poll::Ready(Err(io::ErrorKind::TimedOut.into()))
    }
}

impl AsyncRead for Visitor {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let did = Pin::new(&mut self.tcp).poll_read(cx, buf);
        self.unless_over(cx, did)
    }
}

impl AsyncWrite for Visitor {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let did = Pin::new(&mut self.tcp).poll_write(cx, buf);
        self.unless_over(cx, did)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let did = Pin::new(&mut self.tcp).poll_write_vectored(cx, bufs);
        self.unless_over(cx, did)
    }

    fn is_write_vectored(&self) -> bool {
        self.tcp.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.tcp).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.tcp).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn only_a_silent_connection_is_ended() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = listener.local_addr().unwrap();
        let gate = Gate::new(Default::default(), 10);
        let silence = Duration::from_millis(200);
        let mut door = Door {
            listener,
            gate,
            silence,
        };
        let mut client = TcpStream::connect(at).await.unwrap();
        let (mut visitor, _) = axum::serve::Listener::accept(&mut door).await;
        // hearing something, or being told something, both count
        for n in 0..6 {
            tokio::time::sleep(silence / 2).await;
            if n % 2 == 0 {
                client.write_all(b"x").await.unwrap();
                assert_eq!(visitor.read_u8().await.unwrap(), b'x');
            } else {
                visitor.write_all(b"y").await.unwrap();
            }
        }
        let began = Instant::now();
        let ended = visitor.read_u8().await.unwrap_err();
        assert_eq!(ended.kind(), io::ErrorKind::TimedOut);
        assert!(began.elapsed() >= silence / 2);
    }
}
