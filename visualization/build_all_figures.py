"""Build all six publication figures (PDF + 300-DPI PNG) from PRMPNN evaluation JSONs."""
from .plot_fig1_architecture import build_fig1
from .plot_fig2_benchmark_efficiency import build_fig2
from .plot_fig3_mechanism_iteration import build_fig3
from .plot_fig4_biophysics_where_why import build_fig4
from .plot_fig5_af3_engineering import build_fig5
from .plot_fig6_atomic_cases import build_fig6


def main():
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()


if __name__ == "__main__":
    main()
