"""Ancla nativa para volver al inicio sin recargar la página (Obsidian Quant)."""
import streamlit as st


def install_navigation():
    st.markdown(
        """<style>
.oracle-page-top{height:0;scroll-margin-top:4rem}
.oracle-back-top{display:none}
@media(max-width:768px){
.oracle-back-top{
    display:inline-flex;position:fixed;right:.85rem;bottom:1.1rem;z-index:1000;
    align-items:center;gap:.35rem;min-height:42px;padding:.5rem .85rem;
    border:1px solid rgba(16,185,129,.45);border-radius:999px;
    background:rgba(18,22,31,.92);backdrop-filter:blur(8px);
    color:#34D399!important;text-decoration:none;font-size:.78rem;font-weight:700;
    box-shadow:0 6px 20px rgba(0,0,0,.45)
}
.oracle-back-top:focus-visible{outline:2px solid #10B981;outline-offset:3px}
}
</style><div id="oracle-page-top" class="oracle-page-top"></div>
<a href="#oracle-page-top" target="_self" class="oracle-back-top" aria-label="Volver al inicio">↑ Arriba</a>""",
        unsafe_allow_html=True,
    )
