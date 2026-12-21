//! Plotting builtins in the interpreter and transpiler. Every figure is printed to a file
//! under the system temp directory, never into the source tree.

use rustmatic_script::{run_to_string, transpile};
use rustmatic_script::transpile::transpile_numeric;

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}\n{src}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

/// Runs `src`, prints the figure to a temp SVG and returns its text.
fn svg(tag: &str, src: &str) -> String {
    let path = std::env::temp_dir().join(format!("rustmatic_plotting_{tag}.svg"));
    let p = path.to_string_lossy().replace('\\', "/");
    run(&format!("{src}\nprint('-dsvg', '{p}');"));
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).ok();
    text
}

#[test]
fn line_plots_with_specs_and_properties() {
    let s = svg("lines", "x = 0:0.5:3; plot(x, x, 'r--o', x, 2*x, ':', 'LineWidth', 2, 'Color', [0 0.5 0]); legend('a', 'b');");
    assert_eq!(s.matches("<polyline").count(), 2);
    // Trailing properties apply to every line of the call, as in Octave.
    assert!(!s.contains("#ff0000") && s.matches("stroke=\"#008000\" stroke-width=\"2.7\"").count() >= 2 && s.contains("stroke-dasharray=\"6,4\""));
    assert!(s.contains(">a</text>") && s.contains(">b</text>"));
    // Matrix columns become separate series; DisplayName feeds the legend.
    let s = svg("cols", "plot([1 2; 3 4; 5 6], 'DisplayName', 'col'); legend('show');");
    assert_eq!(s.matches("<polyline").count(), 2);
    assert_eq!(s.matches(">col</text>").count(), 2);
    assert!(run_err("plot(1:3, 'LineWidth')").contains("plot"));
    assert!(run_err("plot(1:3, 1:3, 'Color', 'nocolor')").contains("invalid color"));
}

#[test]
fn log_axes_stairs_stem_area_errorbar() {
    let s = svg("log", "x = logspace(0, 3, 10); loglog(x, x.^2); grid minor;");
    assert!(s.contains("10<tspan"));
    for (tag, src) in [
        ("semilogx", "semilogx(1:10, 1:10)"),
        ("semilogy", "semilogy(1:10, exp(1:10))"),
        ("stairs", "stairs(1:5, [1 3 2 4 1])"),
        ("stem", "stem(1:5, [1 -1 2 -2 0], 'filled')"),
        ("area", "area(1:4, [1 3 2 4])"),
        ("fill", "fill([0 1 1 0], [0 0 1 1], 'g')"),
        ("patch", "patch([0 1 0.5], [0 0 1], [1 0 0])"),
        ("errorbar", "errorbar(1:3, [2 3 4], [0.1 0.2 0.3])"),
        ("errorbar_xy", "errorbar(1:3, [2 3 4], [0.1 0.2 0.3], [0.1 0.1 0.1], [0.2 0.2 0.2], [0.1 0.1 0.1])"),
        ("polar", "t = linspace(0, 2*pi, 30); polar(t, 1 + cos(t))"),
        ("quiver", "[x, y] = meshgrid(1:3); quiver(x, y, -y, x)"),
        ("scatter", "scatter(1:4, [4 3 2 1], [10 20 30 40], [1 2 3 4], 'filled')"),
        ("scatter3", "scatter3(1:4, 4:-1:1, [1 2 1 2])"),
        ("plot3", "t = 0:0.1:6; plot3(sin(t), cos(t), t); view(30, 20); zlabel('z')"),
        ("line", "plot(1:3); line([1 3], [3 1], 'Color', 'k')"),
    ] {
        let s = svg(tag, src);
        assert!(s.starts_with("<svg") && s.matches('<').count() > 10, "{tag}: {s}");
    }
    let s = svg("line_keeps", "plot(1:3); line([1 3], [3 1]);");
    assert_eq!(s.matches("<polyline").count(), 2, "line() adds to the axes without hold");
}

#[test]
fn fplot_evaluates_handles() {
    let s = svg("fplot", "fplot(@(x) x.^2, [0 2], 'r')");
    assert_eq!(s.matches("<polyline").count(), 1);
    assert!(s.contains("#ff0000"));
    // A non-vectorised function falls back to element-wise evaluation.
    assert_eq!(run("[x, y] = fplot(@(t) max(t, 0), [-1 1]); printf('%d %d %g\\n', numel(x), size(y, 1), y(end));"), "200 200 1\n");
    assert_eq!(run("function y = sq(x)\n y = x * x;\nend\n[x, y] = fplot('sq', [0 3]); disp(y(end))"), "9\n");
}

#[test]
fn bars_histograms_and_pie() {
    let s = svg("bar", "bar([1 2; 3 4; 5 6], 'stacked'); xticks(1:3); xticklabels({'a', 'b', 'c'});");
    assert!(s.contains(">a</text>") && s.contains(">c</text>"));
    assert!(svg("barh", "barh([3 1 2], 0.5)").contains("<rect"));
    assert_eq!(run("[nn, xx] = hist([1 2 2 3 3 3], 3); disp(nn); disp(xx)"), "   1   2   3\n   1.3333   2.0000   2.6667\n");
    assert_eq!(run("nn = hist([1 2 2 5], [1 5]); disp(nn)"), "   3   1\n");
    assert!(svg("hist", "hist(randn(1, 100), 10)").contains("<rect"));
    assert_eq!(run("n = histogram([1 1 2 9], 2); disp(n)"), "   3   1\n");
    let s = svg("pie", "pie([1 2 3]); legend({'x', 'y', 'z'})");
    assert!(s.contains("<polygon") && s.contains(">z</text>") && s.contains(">50%</text>"));
}

#[test]
fn surfaces_images_and_contours() {
    let s = svg("surf", "[x, y] = meshgrid(-2:0.5:2); z = x.^2 - y.^2; surf(x, y, z); colormap('jet'); colorbar; shading('interp');");
    assert!(s.matches("<polygon").count() > 50);
    assert!(svg("mesh", "mesh(magic(6)); view(-30, 45)").contains("<polygon"));
    let s = svg("imagesc", "imagesc(magic(4)); colormap(gray); colorbar; caxis([0 20]);");
    assert!(s.matches("<rect").count() >= 16);
    assert!(svg("image", "image([1 2; 3 4])").contains("<rect"));
    assert!(svg("pcolor", "pcolor(magic(3))").contains("<polygon"));
    let s = svg("contour", "[x, y] = meshgrid(-2:0.25:2); contour(x, y, x.^2 + y.^2, [1 2 3]);");
    assert!(s.matches("<polyline").count() >= 3);
    assert!(svg("contourf", "contourf(magic(8), 5); colorbar").contains("<polygon"));
    assert_eq!(run("c = contour([0 1; 1 2], [1 1]); disp(size(c, 1)); disp(c(1, 1))"), "2\n1\n");
    assert_eq!(run("m = colormap('hot'); disp(size(m)); g = gray(3); disp(g(2, :))"), "   64    3\n   0.5000   0.5000   0.5000\n");
    assert_eq!(run("clim([1 5]); c = caxis; disp(c)"), "   1   5\n");
}

#[test]
fn axes_queries_ticks_and_annotations() {
    assert_eq!(run("plot([0 3], [0 7]); a = axis; disp(a)"), "   0   3   0   7\n");
    assert_eq!(run("plot(1:3); axis([0 4 -1 5]); disp(xlim); disp(ylim)"), "   0   4\n  -1   5\n");
    assert_eq!(run("plot(1:3); xlim([2 3]); xticks([2 2.5 3]); disp(xticks)"), "   2.0000   2.5000   3.0000\n");
    run("plot(1:3); axis equal; axis tight; axis square; axis off; axis on; axis auto; axis ij; axis xy; box('off'); grid minor; hold all; hold off;");
    let s = svg("annot", "plot(1:3); text(2, 2, 'here & there'); title('T', 'FontSize', 14); zlabel('z'); legend('d', 'Location', 'southwest'); legend('off');");
    assert!(s.contains("here &amp; there") && !s.contains(">d</text>"));
    let s = svg("sgtitle", "subplot(1, 2, 1); plot(1:3); subplot(1, 2, 2); bar(1:3); sgtitle('Overall');");
    assert!(s.contains(">Overall</text>") && s.matches("<polyline").count() == 1);
    assert!(run_err("axis('sideways')").contains("axis"));
}

#[test]
fn figures_handles_and_saving() {
    assert_eq!(run("figure(3); disp(gcf); h = gca; disp(h > 0); disp(ishold); hold on; disp(ishold)"), "3\n1\n0\n1\n");
    assert_eq!(run("h = plot(1:3); disp(isscalar(h)); clf; drawnow; close all; disp(1)"), "1\n1\n");
    assert!(run_err("plot(1:3); print('-dpng', 'out.png')").contains("SVG"));
    assert!(run_err("plot(1:3); saveas(1, 'out.pdf')").contains("SVG"));
    let path = std::env::temp_dir().join("rustmatic_plotting_saveas.svg");
    let p = path.to_string_lossy().replace('\\', "/");
    run(&format!("plot(1:3); saveas(gcf, '{p}');"));
    assert!(std::fs::read_to_string(&path).unwrap().contains("<polyline"));
    std::fs::remove_file(&path).ok();
}

#[test]
fn complex_data_plots_imaginary_against_real() {
    let s = svg("complex", "z = exp(1i * linspace(0, pi, 5)); plot(z, 'b')");
    assert_eq!(s.matches("<polyline").count(), 1);
    assert!(run_err("surf(1i * ones(3))").contains("complex"));
}

#[test]
fn transpiler_emits_plot_calls() {
    let rs = transpile("x = 1:5;\nsemilogy(x, exp(x), 'r--', 'LineWidth', 2);\nlegend({'e'});\naxis tight\nhold on\nbar(x, x, 'stacked');\nc = jet(8);\n[nn, xx] = hist(x, 3);").unwrap();
    assert!(rs.contains(r#"plot::call("semilogy", &[plot::PlotArg::Num("#));
    assert!(rs.contains(r#"plot::PlotArg::Str("LineWidth".to_string())"#));
    assert!(rs.contains(r#"plot::PlotArg::List(vec!["e".to_string()])"#));
    assert!(rs.contains(r#"plot::call("axis", &[plot::PlotArg::Str("tight".to_string())], 0)?;"#));
    assert!(rs.contains(r#"__call1("jet""#) && rs.contains(r#"__call("hist""#));
    for src in ["fplot(@(x) x.^2, [0 1])", "plot(1:3, 'Color', {1})", "legend({x})", "plot(1i * (1:3))"] {
        let e = transpile_numeric(src).unwrap_err();
        assert!(e.message.starts_with("transpile:"), "{src}: {e}");
        assert!(transpile(src).is_ok(), "{src}");
    }
}
