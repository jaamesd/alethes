//! A TCP relay that can make the path to a notary slow, silent or broken.
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio::time::Instant;

#[derive(Default)]
pub struct Control {
    /// added to every chunk, each way
    pub delay_ms: AtomicU64,
    /// while set nothing is forwarded, and nothing is lost
    pub stalled: AtomicBool,
    cut: AtomicU64,
    gone: AtomicBool,
    pub accepted: AtomicU64,
}

impl Control {
    /// Closes every connection open now; new ones are accepted as before.
    pub fn drop_connections(&self) {
        self.cut.fetch_add(1, Ordering::SeqCst);
    }

    /// While gone the notary cannot be reached at all: nothing open survives, nothing new opens.
    pub fn vanish(&self, gone: bool) {
        self.gone.store(gone, Ordering::SeqCst);
        if gone {
            self.drop_connections();
        }
    }
}

pub struct Proxy {
    pub addr: SocketAddr,
    pub control: Arc<Control>,
    task: tokio::task::JoinHandle<()>,
}

impl Proxy {
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.task.abort();
    }
}

// Chunks are stamped on arrival and released when their time comes, so delay
// is added to each without making one wait for the one before.
async fn pump(mut from: OwnedReadHalf, mut to: OwnedWriteHalf, control: Arc<Control>, born: u64) {
    let (queue, mut due) = mpsc::unbounded_channel::<(Instant, Vec<u8>)>();
    let alive = |c: &Control| c.cut.load(Ordering::SeqCst) == born;
    let reader_control = control.clone();
    let reader = async move {
        let mut buf = vec![0u8; 16384];
        while alive(&reader_control) {
            let Ok(read) =
                tokio::time::timeout(Duration::from_millis(20), from.read(&mut buf)).await
            else {
                continue;
            };
            let n = match read {
                Ok(n) if n > 0 => n,
                _ => break,
            };
            let delay = Duration::from_millis(reader_control.delay_ms.load(Ordering::SeqCst));
            if queue
                .send((Instant::now() + delay, buf[..n].to_vec()))
                .is_err()
            {
                break;
            }
        }
    };
    let writer = async move {
        loop {
            let next = tokio::time::timeout(Duration::from_millis(20), due.recv()).await;
            if !alive(&control) {
                break;
            }
            let (at, bytes) = match next {
                Ok(Some(item)) => item,
                Ok(None) => break,
                Err(_) => continue,
            };
            tokio::time::sleep_until(at).await;
            while control.stalled.load(Ordering::SeqCst) && alive(&control) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            if !alive(&control) || to.write_all(&bytes).await.is_err() {
                break;
            }
        }
        let _ = to.shutdown().await;
    };
    tokio::join!(reader, writer);
}

pub async fn spawn(upstream: SocketAddr) -> Proxy {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let control = Arc::new(Control::default());
    let shared = control.clone();
    let task = tokio::spawn(async move {
        loop {
            let Ok((client, _)) = listener.accept().await else {
                break;
            };
            if shared.gone.load(Ordering::SeqCst) {
                continue;
            }
            shared.accepted.fetch_add(1, Ordering::SeqCst);
            let control = shared.clone();
            tokio::spawn(async move {
                let born = control.cut.load(Ordering::SeqCst);
                let Ok(server) = TcpStream::connect(upstream).await else {
                    return;
                };
                let _ = (client.set_nodelay(true), server.set_nodelay(true));
                let (client_in, client_out) = client.into_split();
                let (server_in, server_out) = server.into_split();
                tokio::join!(
                    pump(client_in, server_out, control.clone(), born),
                    pump(server_in, client_out, control, born),
                );
            });
        }
    });
    Proxy {
        addr,
        control,
        task,
    }
}
