const STUDIOS = {
  matrix: {
    title: "Matrix Operations & 2D Geometric Transforms",
    desc: "Singularity diagnostics, slogdet, inverses, adjugates, Kronecker/Hadamard products, and 2D linear maps.",
    endpoint: "/api/matrix/ops",
    fields: [
      { id: "op", label: "Operation", type: "select", value: "analysis", options: [
        ["analysis", "Full Rank & Singularity Analysis"],
        ["transform_2d", "2D Geometric Transformation Plot"],
        ["inverse", "Matrix Inverse (A⁻¹)"],
        ["adjugate", "Cofactor & Adjugate"],
        ["add", "Addition (A + B)"],
        ["multiply", "Multiplication (AB)"],
        ["hadamard", "Hadamard Product (A ∘ B)"],
        ["kronecker", "Kronecker Product (A ⊗ B)"],
        ["power", "Matrix Power (Aⁿ)"]
      ]},
      { id: "matrix_a", label: "Matrix A (rows ';', cols ',')", type: "textarea", value: "2, -1; 1, 2" },
      { id: "matrix_b", label: "Matrix B (when needed)", type: "textarea", value: "1, 0; 0, 3" },
      { id: "power", label: "Power n", type: "number", value: 3 }
    ]
  },
  decompositions: {
    title: "LU, Cholesky, LDL, QR (Householder / MGS-2) & SVD",
    desc: "Backward-stable matrix factorizations, Eckart–Young low-rank truncation, and Moore–Penrose pseudoinverses.",
    endpoint: "/api/decompositions",
    fields: [
      { id: "method", label: "Factorization", type: "select", value: "svd", options: [
        ["svd", "SVD & Low-Rank Truncation"],
        ["qr_householder", "Householder QR (LAPACK)"],
        ["qr_mgs2", "Twice-Reorthogonalized MGS-2 QR"],
        ["lu", "Partial-Pivoted LU (PA = LU)"],
        ["cholesky", "Cholesky (A = LLᴴ)"],
        ["ldl", "Symmetric Indefinite LDLᴴ"],
        ["pseudoinverse", "Moore–Penrose Pseudoinverse A⁺"]
      ]},
      { id: "matrix_a", label: "Matrix A", type: "textarea", value: "1, 2; 3, 4; 5, 6" },
      { id: "rank_k", label: "Truncation Rank k (SVD)", type: "number", value: 1 }
    ]
  },
  systems: {
    title: "Linear Systems, Four Fundamental Subspaces & Gram–Schmidt",
    desc: "Rouché–Capelli classification, QR/SVD least squares, subspace orthogonality, and Modified Gram–Schmidt.",
    endpoint: "/api/systems",
    fields: [
      { id: "mode", label: "Mode", type: "select", value: "solve", options: [
        ["solve", "Solve Linear System AX = B"],
        ["subspaces", "Four Fundamental Subspaces"],
        ["gram_schmidt", "Modified Gram–Schmidt Orthonormalization"]
      ]},
      { id: "matrix_a", label: "Matrix A", type: "textarea", value: "2, 1, -1; -3, -1, 2; -2, 1, 2" },
      { id: "matrix_b", label: "Right-Hand Side B", type: "textarea", value: "8; -11; -3" },
      { id: "vectors", label: "Vectors (for Gram–Schmidt, '|' separated)", type: "text", value: "1,1,0 | 1,0,1 | 0,1,1" }
    ]
  },
  spectral: {
    title: "Eigenvalues, Schur Form, Definiteness & Matrix Functions",
    desc: "Multiplicities, perturbation sensitivity, Schur triangulation, Sylvester/quadratic surfaces, GEP pencils, and exp(A).",
    endpoint: "/api/spectral",
    fields: [
      { id: "mode", label: "Spectral Studio", type: "select", value: "eigen", options: [
        ["eigen", "Eigenvalues, Diagonalization & Perturbation"],
        ["schur", "Complex Schur Decomposition (A = ZTZᴴ)"],
        ["definiteness", "Definiteness, Sylvester & 3D Quadratic Form"],
        ["generalized", "Generalized Eigenproblem (Av = λBv)"],
        ["matrix_functions", "Matrix Functions (expm, logm, sqrtm, Linear ODE)"]
      ]},
      { id: "matrix_a", label: "Square Matrix A", type: "textarea", value: "2, -1; -1, 2" },
      { id: "matrix_b", label: "Matrix B (Generalized Eigen)", type: "textarea", value: "1, 0; 0, 0" },
      { id: "func_name", label: "Matrix Function", type: "select", value: "expm", options: [
        ["expm", "exp(A) + Linear ODE Phase Portrait"],
        ["logm", "log(A)"],
        ["sqrtm", "sqrt(A)"],
        ["sin", "sin(A)"],
        ["cos", "cos(A)"]
      ]}
    ]
  },
  calculus: {
    title: "AST-Safe Symbolic Calculus & Reverse-Mode AutoDiff DAG",
    desc: "Zero-eval ASCII AST symbolic gradients/Hessians, topological backpropagation graphs, and matrix calculus rules.",
    endpoint: "/api/calculus",
    fields: [
      { id: "mode", label: "Calculus Mode", type: "select", value: "symbolic", options: [
        ["symbolic", "Symbolic Gradient & Hessian (AST-Whitelisted)"],
        ["autodiff_graph", "Reverse-Mode AutoDiff Computational Graph"],
        ["matrix_identities", "Matrix Calculus Derivative Identities"]
      ]},
      { id: "expr", label: "Expression f(x, y, z)", type: "text", value: "x**2 * y + sin(z)" },
      { id: "vars", label: "Variables", type: "text", value: "x, y, z" },
      { id: "x", label: "AutoDiff x", type: "number", value: 2.0 },
      { id: "y", label: "AutoDiff y", type: "number", value: 3.0 }
    ]
  },
  solvers: {
    title: "Sparse Matrices & Preconditioned Krylov Solvers",
    desc: "Compare CG, GMRES, Jacobi, and matrix-free SuperLU ILU preconditioners on sparse Poisson & SPD systems.",
    endpoint: "/api/solvers",
    fields: [
      { id: "problem", label: "Sparse System", type: "select", value: "poisson_1d", options: [
        ["poisson_1d", "1D Poisson Laplacian (SPD)"],
        ["poisson_2d", "2D Poisson Laplacian (Kronecker)"],
        ["random_spd", "Random Sparse SPD"]
      ]},
      { id: "n", label: "Grid / Matrix Size N", type: "number", value: 30 }
    ]
  },
  optimization: {
    title: "Unconstrained Numerical Optimization Trajectories",
    desc: "Side-by-side convergence of Quasi-Newton BFGS, Newton's Method, and Adam over classic non-convex landscapes.",
    endpoint: "/api/optimization",
    fields: [
      { id: "fn", label: "Benchmark Surface", type: "select", value: "rosenbrock", options: [
        ["rosenbrock", "Rosenbrock Banana Valley"],
        ["himmelblau", "Himmelblau Multi-Modal"],
        ["sphere", "Convex Quadratic Sphere"]
      ]},
      { id: "x0", label: "Initial Point x₀", type: "text", value: "-1.2, 1.0" }
    ]
  },
  diffeq: {
    title: "Numerical Quadrature, Adaptive ODEs & PDE Physics",
    desc: "Simpson/Gauss–Legendre integration, RK45/BDF ODEs, 2D Poisson FDM, Crank–Nicolson Heat, Wave, FEM & FVM.",
    endpoint: "/api/differential_eqs",
    fields: [
      { id: "mode", label: "Simulation", type: "select", value: "poisson_2d", options: [
        ["poisson_2d", "2D Poisson PDE Surface (FDM)"],
        ["heat_1d", "1D Heat Diffusion (Crank–Nicolson)"],
        ["wave_1d", "1D Wave Propagation (Leapfrog CFL)"],
        ["fvm_advection", "1D Upwind Finite Volume (Conservative)"],
        ["fem_1d", "1D Galerkin Finite Element (P1 FEM)"],
        ["ode_ivp", "Harmonic Oscillator ODE (RK45 / BDF)"],
        ["integration", "Quadrature (Simpson's 1/3 vs Gauss–Legendre)"]
      ]},
      { id: "expr", label: "Formula (Source f(x,y) or Integrand f(x))", type: "text", value: "sin(pi*x)*sin(pi*y)" },
      { id: "nx", label: "Grid Resolution Nx", type: "number", value: 25 },
      { id: "ode_method", label: "ODE Method", type: "select", value: "RK45", options: [
        ["RK45", "RK45 (Explicit Adaptive)"],
        ["BDF", "BDF (Implicit Stiff)"],
        ["Radau", "Radau (Implicit Stiff)"]
      ]}
    ]
  }
};

let activeStudio = "matrix";

function currentTol() {
  const exp = Number(document.getElementById("tol-slider").value);
  return Math.pow(10, -exp);
}

function setStatus(state, text) {
  const pill = document.getElementById("status-pill");
  pill.className = `pill pill-${state}`;
  pill.textContent = text;
}

function renderControls(studioKey) {
  const cfg = STUDIOS[studioKey];
  document.getElementById("studio-title").textContent = cfg.title;
  document.getElementById("studio-desc").textContent = cfg.desc;

  const container = document.getElementById("controls-card");
  container.innerHTML = "";

  for (const f of cfg.fields) {
    const wrap = document.createElement("div");
    wrap.className = "field";
    const lbl = document.createElement("label");
    lbl.htmlFor = `field-${f.id}`;
    lbl.textContent = f.label;
    wrap.appendChild(lbl);

    let input;
    if (f.type === "select") {
      input = document.createElement("select");
      for (const [val, txt] of f.options) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = txt;
        if (val === f.value) opt.selected = true;
        input.appendChild(opt);
      }
    } else if (f.type === "textarea") {
      input = document.createElement("textarea");
      input.value = f.value;
    } else {
      input = document.createElement("input");
      input.type = f.type;
      input.value = f.value;
      if (f.type === "number") input.step = "any";
    }
    input.id = `field-${f.id}`;
    input.dataset.fieldId = f.id;
    wrap.appendChild(input);
    container.appendChild(wrap);
  }

  const btnWrap = document.createElement("div");
  btnWrap.className = "field";
  const btn = document.createElement("button");
  btn.className = "btn-primary";
  btn.textContent = "Run Computation";
  btn.addEventListener("click", runActiveStudio);
  btnWrap.appendChild(btn);
  container.appendChild(btnWrap);
}

async function runActiveStudio() {
  const cfg = STUDIOS[activeStudio];
  const payload = { tol: currentTol() };
  for (const f of cfg.fields) {
    const el = document.getElementById(`field-${f.id}`);
    payload[f.id] = f.type === "number" ? Number(el.value) : el.value;
  }

  const errBanner = document.getElementById("error-banner");
  errBanner.classList.add("hidden");
  setStatus("busy", "Computing...");

  try {
    const resp = await fetch(cfg.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `Request failed (${resp.status})`);
    }
    renderResults(data);
    setStatus("ok", "Done");
  } catch (err) {
    errBanner.textContent = `Error: ${err.message}`;
    errBanner.classList.remove("hidden");
    setStatus("err", "Error");
  }
}

function renderResults(data) {
  const metricsRow = document.getElementById("metrics-row");
  metricsRow.innerHTML = "";
  for (const m of data.metrics || []) {
    const card = document.createElement("div");
    card.className = "metric-card";
    card.innerHTML = `<div class="metric-label">${m.label}</div><div class="metric-value">${m.value}</div>`;
    metricsRow.appendChild(card);
  }

  const latexRow = document.getElementById("latex-row");
  latexRow.innerHTML = "";
  for (const b of data.latex_blocks || []) {
    const card = document.createElement("div");
    card.className = "latex-card";
    const h = document.createElement("h4");
    h.textContent = b.label;
    const mathEl = document.createElement("div");
    if (window.katex) {
      try {
        window.katex.render(b.latex, mathEl, { displayMode: true, throwOnError: false });
      } catch {
        mathEl.textContent = b.latex;
      }
    } else {
      mathEl.textContent = b.latex;
    }
    card.appendChild(h);
    card.appendChild(mathEl);
    latexRow.appendChild(card);
  }

  const figRow = document.getElementById("figures-row");
  figRow.innerHTML = "";
  for (const fig of data.figures || []) {
    const card = document.createElement("div");
    card.className = "figure-card";
    figRow.appendChild(card);
    if (window.Plotly) {
      const darkLayout = Object.assign({}, fig.layout || {}, {
        paper_bgcolor: "#12192e",
        plot_bgcolor: "#18223d",
        font: { color: "#e6ecf8" },
        autosize: true
      });
      window.Plotly.newPlot(card, fig.data || [], darkLayout, { responsive: true });
    } else {
      card.textContent = "Plotly.js CDN unavailable offline.";
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const slider = document.getElementById("tol-slider");
  const tolDisp = document.getElementById("tol-display");
  slider.addEventListener("input", () => {
    tolDisp.textContent = `1e-${slider.value}`;
  });

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeStudio = btn.dataset.studio;
      renderControls(activeStudio);
      runActiveStudio();
    });
  });

  renderControls(activeStudio);
  runActiveStudio();
});
