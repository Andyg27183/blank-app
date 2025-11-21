import numpy as np
import mpmath as mp
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="3D Math Playground",
    page_icon="🧮",
    layout="wide",
)

st.title("🌀 Complex Mathematics in 3D")
st.markdown(
    "Explore how iconic complex analysis objects weave together with number theory and waves."
)


@st.cache_data(show_spinner=False)
def compute_zeta_grid(sigma_vals, t_vals):
    zeta_vals = []
    for sigma in sigma_vals:
        row = [mp.zeta(complex(sigma, t)) for t in t_vals]
        zeta_vals.append(row)
    return np.abs(np.array(zeta_vals, dtype=np.complex128))


@st.cache_data(show_spinner=False)
def compute_zeta_line(t_vals):
    return np.array([mp.zeta(complex(0.5, t)) for t in t_vals], dtype=np.complex128)


@st.cache_data(show_spinner=False)
def prime_list(limit=5000):
    primes = []
    sieve = [True] * (limit + 1)
    for num in range(2, limit + 1):
        if sieve[num]:
            primes.append(num)
            step = num
            sieve[num * num : limit + 1 : step] = [False] * len(
                range(num * num, limit + 1, step)
            )
    return primes


def euler_identity_plot():
    theta = np.linspace(0, 2 * np.pi, 400)
    x = np.cos(theta)
    y = np.sin(theta)
    z = theta / (2 * np.pi)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="lines",
            line=dict(color=theta, colorscale="Viridis", width=6),
            name="e^{i\\theta}",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[-1],
            y=[0],
            z=[0.5],
            mode="markers+text",
            marker=dict(size=6, color="crimson"),
            text=["$e^{i\\pi}+1=0$"],
            textposition="top center",
            name="Euler identity",
        )
    )
    fig.update_layout(
        scene=dict(
            xaxis_title="Re",
            yaxis_title="Im",
            zaxis_title="Normalized angle",
            aspectmode="cube",
        ),
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
    )
    return fig


def zeta_surface():
    sigma_vals = np.linspace(0.2, 0.8, 40)
    t_vals = np.linspace(0, 40, 120)
    abs_vals = compute_zeta_grid(sigma_vals, t_vals)
    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=sigma_vals,
            y=t_vals,
            z=np.log1p(abs_vals.T),
            colorscale="Magma",
            opacity=0.9,
            name="|ζ(s)|",
        )
    )
    zeros = [14.134725, 21.02204, 25.01086, 30.42488, 32.93506, 37.58618]
    fig.add_trace(
        go.Scatter3d(
            x=[0.5] * len(zeros),
            y=zeros,
            z=[0] * len(zeros),
            mode="markers",
            marker=dict(color="lime", size=5, symbol="diamond"),
            name="Non-trivial zeros",
        )
    )
    fig.update_layout(
        scene=dict(
            xaxis_title="Re(s)",
            yaxis_title="Im(s)",
            zaxis_title="log(1+|ζ|)",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
        ),
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h"),
    )
    return fig


def zeta_wave_view(camera):
    t_vals = np.linspace(0, 50, 320)
    zeta_vals = compute_zeta_line(t_vals)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=np.full_like(t_vals, 0.5),
            y=t_vals,
            z=zeta_vals.real,
            mode="lines",
            line=dict(color=zeta_vals.imag, colorscale="Ice", width=6),
            name="Re ζ(1/2+it)",
        )
    )
    fig.update_layout(
        scene=dict(
            xaxis_title="Re(s)=1/2",
            yaxis_title="Im(s)",
            zaxis_title="Re ζ",
            camera=camera,
        ),
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
    )
    return fig, t_vals, zeta_vals


def fourier_decomposition(zeta_vals, t_vals):
    re_signal = zeta_vals.real
    fft_vals = np.fft.rfft(re_signal)
    freqs = np.fft.rfftfreq(len(re_signal), d=(t_vals[1] - t_vals[0]))
    fig = go.Figure(
        go.Bar(x=freqs, y=np.abs(fft_vals), marker_color="indianred")
    )
    fig.update_layout(
        xaxis_title="Frequency (1/unit t)",
        yaxis_title="Amplitude",
        title="Fourier components of Re ζ(1/2+it)",
        bargap=0.02,
        margin=dict(l=10, r=10, t=40, b=30),
    )
    return fig


def prime_spiral():
    primes = prime_list(2500)
    positions_x = []
    positions_y = []
    positions_z = []
    colors = []
    for idx, p in enumerate(primes, start=1):
        radius = np.sqrt(p)
        angle = np.log(p)
        positions_x.append(radius * np.cos(angle))
        positions_y.append(radius * np.sin(angle))
        li_gap = mp.li(p) - idx
        positions_z.append(li_gap)
        colors.append(li_gap)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=positions_x,
            y=positions_y,
            z=positions_z,
            mode="markers",
            marker=dict(
                size=4,
                color=colors,
                colorscale="Turbo",
                colorbar=dict(title="li(p)-π(p)"),
            ),
            name="Prime logarithmic helix",
        )
    )
    fig.update_layout(
        scene=dict(
            xaxis_title="√p cos(log p)",
            yaxis_title="√p sin(log p)",
            zaxis_title="li(p) - π(p)",
            camera=dict(eye=dict(x=1.4, y=1.2, z=1.1)),
        ),
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
    )
    return fig


with st.sidebar:
    st.header("Navigation")
    st.write("Switch between themed 3D views to explore the landscape of analytic number theory.")
    st.markdown("Use your mouse to rotate, pan, and zoom each 3D plot.")

view1, view2, view3, view4 = st.tabs(
    [
        "View 1: Euler Identity",
        "View 2: Riemann Zeta & Critical Line",
        "View 3: Fourier Wave Decomposition",
        "View 4: Prime Logarithmic Helix",
    ]
)

with view1:
    st.subheader("Euler's identity lives on the unit circle")
    st.latex(r"e^{i\theta} = \cos \theta + i \sin \theta")
    st.write(
        "Follow the unit circle in 3D: the angle becomes height while the complex value traces a helix."
    )
    st.plotly_chart(euler_identity_plot(), use_container_width=True)

with view2:
    st.subheader("Riemann zeta function near the critical line")
    st.latex(r"\zeta(s) = \sum_{n=1}^{\infty} \frac{1}{n^s}")
    st.markdown(
        "We render log-magnitude of $\zeta(s)$ across a vertical strip and mark classic non-trivial zeros on the critical line $\Re(s)=\tfrac{1}{2}$."
    )
    st.plotly_chart(zeta_surface(), use_container_width=True)
    st.caption(
        "Brightness represents log(1+|ζ|); the valley at Re(s)=1/2 contains the celebrated zeros tied to primes."
    )

with view3:
    st.subheader("Rotate the zeta wave and decompose it with Fourier")
    st.latex(r"\zeta\left(\tfrac{1}{2}+it\right)")
    camera_choice = st.selectbox(
        "Choose a camera position",
        options={
            "Left orbit": dict(eye=dict(x=-1.5, y=1.4, z=0.8)),
            "Front": dict(eye=dict(x=0.8, y=1.5, z=0.8)),
            "Top-down": dict(eye=dict(x=0, y=0, z=2.0)),
        },
    )
    wave_fig, t_vals, zeta_vals = zeta_wave_view(camera_choice)
    st.plotly_chart(wave_fig, use_container_width=True)
    st.markdown(
        "Looking from different angles reveals ripples that can be decomposed into frequencies with a Fourier transform of $\Re\,\zeta(\tfrac{1}{2}+it)$."
    )
    st.plotly_chart(fourier_decomposition(zeta_vals, t_vals), use_container_width=True)

with view4:
    st.subheader("Prime logarithmic helix vs. the logarithmic integral")
    st.latex(r"\pi(x) \approx \operatorname{li}(x)")
    st.write(
        "Each prime sits on a spiral whose height records how the logarithmic integral over- or under-shoots the prime-counting function."
    )
    st.plotly_chart(prime_spiral(), use_container_width=True)
    st.caption(
        "Colors show li(p) - π(p), reflecting the fluctuations encoded by the Riemann Hypothesis."
    )
