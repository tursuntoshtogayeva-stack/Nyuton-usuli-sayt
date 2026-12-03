from typing import Any

import streamlit as st
import numpy as np
import sympy as sp
import pandas as pd
from numpy import ndarray, dtype

# Sahifa sozlamalari
st.set_page_config(page_title="Nyuton Usuli Kalkulyatori", page_icon="🧮", layout="centered")

st.title("🧮 Chiziqsiz Tenglamalar Sistemasini Yechish")
st.subheader("Nyuton (Nyuton–Rafson) iteratsion usuli")
st.markdown("Ushbu veb-ilova **Sonli usullar** fani kurs ishi doirasida ishlab chiqilgan.")

st.divider()

# Tayyor misollarni tanlash
misol = st.selectbox(
    "Tayyor misolni tanlang yoki o'zingiznikini kiriting:",
    [
        "1-Misol (Burden & Faires darsligidan)",
        "2-Misol (Chapra & Canale darsligidan)",
        "Yangi sistema kiritish"
    ]
)

if misol == "1-Misol (Burden & Faires darsligidan)":
    f1_default = "3*x1 - cos(x2) - 0.5"
    f2_default = "x1**2 - 81*(x2 + 0.1)**2 + sin(x2) + 1.06"
    x1_default, x2_default = 0.1, 0.1
elif misol == "2-Misol (Chapra & Canale darsligidan)":
    f1_default = "x1**2 + x1*x2 - 10"
    f2_default = "x2 + 3*x1*(x2**2) - 57"
    x1_default, x2_default = 1.5, 3.5
else:
    f1_default = "x1**2 + x2**2 - 4"
    f2_default = "x1 - x2 - 1"
    x1_default, x2_default = 1.0, 0.5

# Foydalanuvchi kiritish maydonlari
col1, col2 = st.columns(2)
with col1:
    f1_str = st.text_input("1-tenglama: f₁(x₁, x₂) = 0", value=f1_default)
    x1_0 = st.number_input("Boshlang'ich x₁⁽⁰⁾:", value=float(x1_default), format="%.4f")
    eps = st.number_input("Aniqlik (ε):", value=1e-8, format="%.1e")

with col2:
    f2_str = st.text_input("2-tenglama: f₂(x₁, x₂) = 0", value=f2_default)
    x2_0 = st.number_input("Boshlang'ich x₂⁽⁰⁾:", value=float(x2_default), format="%.4f")
    max_iter = st.number_input("Maksimal iteratsiyalar soni:", value=50, step=1)

# Hisoblash tugmasi
if st.button("Sistemani Yechish", type="primary", use_container_width=True):
    try:
        x1, x2 = sp.symbols("x1 x2")
        F_sym = sp.Matrix([sp.sympify(f1_str), sp.sympify(f2_str)])
        J_sym = F_sym.jacobian([x1, x2])

        # Analitik Yakobi matritsasini ekranda ko'rsatish
        st.info("**Avtomatik hisoblangan Yakobi matritsasi J(x):**")
        st.latex(sp.latex(J_sym))

        F_num = sp.lambdify([(x1, x2)], F_sym, "numpy")
        J_num = sp.lambdify([(x1, x2)], J_sym, "numpy")

        x = np.array([x1_0, x2_0], dtype=float)
        jadval = []
        topildi = False

        for k in range(1, int(max_iter) + 1):
            Fx = np.array(F_num(x), dtype=float).flatten()
            Jx: ndarray[tuple[Any, ...], dtype[Any]] = np.array(J_num(x), dtype=float)

            if abs(np.linalg.det(Jx)) < 1e-15:
                st.error(f"❌ Xatolik: {k}-iteratsiyada Yakobi matritsasi determinanti nolga teng bo'lib qoldi!")
                break

            dx = np.linalg.solve(Jx, -Fx)
            x_yangi = x + dx

            err_x = np.linalg.norm(dx, ord=np.inf)
            err_f = np.linalg.norm(np.array(F_num(x_yangi), dtype=float).flatten(), ord=np.inf)

            jadval.append({
                "Iteratsiya (k)": k,
                "x₁⁽ᵏ⁾": f"{x_yangi[0]:.8f}",
                "x₂⁽ᵏ⁾": f"{x_yangi[1]:.8f}",
                "Qadam xatoligi ||Δx||∞": f"{err_x:.2e}",
                "Qoldiq ||F(x)||∞": f"{err_f:.2e}"
            })

            if err_x < eps and err_f < eps:
                st.success(f"✅ Yechim **{k}** ta iteratsiyada muvaffaqiyatli topildi!")
                st.write(f"**Taqribiy yechim:** `x₁* = {x_yangi[0]:.10f}`, &nbsp; `x₂* = {x_yangi[1]:.10f}`")
                topildi = True
                break

            x = x_yangi

        if jadval:
            st.subheader("Iteratsiyalar jarayoni jadvali")
            st.dataframe(pd.DataFrame(jadval), use_container_width=True)

        if not topildi and abs(np.linalg.det(Jx)) >= 1e-15:
            st.warning(f"⚠️ Maksimal {max_iter} ta iteratsiyada berilgan aniqlikka erishilmadi.")

    except Exception as e:
        st.error(f"Tenglamani kiritishda xatolik yuz berdi: {e}")
