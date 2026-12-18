use super::*;
use std::{
    io,
    net::SocketAddr,
    pin::Pin,
    task::{Context, Poll},
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::TcpStream,
    sync::OwnedSemaphorePermit,
    time::{Sleep, sleep},
};

pub(super) struct Limited {
    socket: TcpListener,
    limit: Arc<Semaphore>,
    app: Shared,
}
impl Limited {
    pub fn new(socket: TcpListener, app: Shared) -> Self {
        Self {
            socket,
            app,
            limit: Arc::new(Semaphore::new(256)),
        }
    }
}
impl axum::serve::Listener for Limited {
    type Io = Connection;
    type Addr = SocketAddr;
    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.socket.local_addr()
    }
    async fn accept(&mut self) -> (Connection, Self::Addr) {
        loop {
            let Ok(slot) = self.limit.clone().acquire_owned().await else {
                continue;
            };
            let (socket, addr) = axum::serve::Listener::accept(&mut self.socket).await;
            self.app.counters.connections.fetch_add(1, Relaxed);
            return (
                Connection {
                    socket,
                    app: self.app.clone(),
                    _slot: slot,
                    read: None,
                    write: None,
                },
                addr,
            );
        }
    }
}
type Timer = Option<Pin<Box<Sleep>>>;
pub(super) struct Connection {
    socket: TcpStream,
    app: Shared,
    _slot: OwnedSemaphorePermit,
    read: Timer,
    write: Timer,
}
impl Drop for Connection {
    fn drop(&mut self) {
        self.app.counters.connections.fetch_sub(1, Relaxed);
    }
}
fn timed<T>(
    poll: Poll<io::Result<T>>,
    cx: &mut Context<'_>,
    timer: &mut Timer,
    secs: u64,
) -> Poll<io::Result<T>> {
    if poll.is_ready() {
        *timer = None;
        return poll;
    }
    let deadline = timer.get_or_insert_with(|| Box::pin(sleep(Duration::from_secs(secs))));
    if deadline.as_mut().poll(cx).is_ready() {
        Poll::Ready(Err(io::ErrorKind::TimedOut.into()))
    } else {
        Poll::Pending
    }
}
impl AsyncRead for Connection {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        timed(
            Pin::new(&mut self.socket).poll_read(cx, buf),
            cx,
            &mut self.read,
            300,
        )
    }
}
impl AsyncWrite for Connection {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        timed(
            Pin::new(&mut self.socket).poll_write(cx, buf),
            cx,
            &mut self.write,
            30,
        )
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        timed(
            Pin::new(&mut self.socket).poll_flush(cx),
            cx,
            &mut self.write,
            30,
        )
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.socket).poll_shutdown(cx)
    }
}
