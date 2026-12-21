use rustmatic_script::run_to_string;
use rustmatic_script::transpile::transpile_numeric;
use std::path::PathBuf;

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

/// A fresh, empty temporary directory unique to `tag`, as a forward-slash path usable in scripts.
fn temp_dir(tag: &str) -> String {
    let d: PathBuf = std::env::temp_dir().join(format!("rustmatic_file_io_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d.to_string_lossy().replace('\\', "/")
}

#[test]
fn fopen_fprintf_fgetl_round_trip() {
    let d = temp_dir("lines");
    let src = format!(
        "f = '{d}/a.txt'; fid = fopen(f, 'w'); disp(fid >= 3); fprintf(fid, 'x=%d\\n', [1 2]); fputs(fid, 'last'); fclose(fid);
         fid = fopen(f, 'r');
         while true
           l = fgetl(fid);
           if ~ischar(l), break; end
           printf('[%s]', l);
         end
         printf('\\n%d\\n', feof(fid)); frewind(fid); s = fgets(fid); printf('%d\\n', numel(s)); disp(ftell(fid));
         fseek(fid, -4, 'eof'); disp(fgetl(fid)); fclose(fid);
         [fid, msg] = fopen('{d}/missing.txt'); disp(fid); disp(msg);
         fid = fopen(f, 'a'); fprintf(fid, '\\nmore'); fclose(fid); disp(fileread(f));"
    );
    assert_eq!(run(&src), "1\n[x=1][x=2][last]\n1\n4\n4\nlast\n-1\nNo such file or directory\nx=1\nx=2\nlast\nmore\n");
}

#[test]
fn fwrite_fread_precisions() {
    let d = temp_dir("binary");
    let src = format!(
        "f = '{d}/b.bin'; fid = fopen(f, 'wb'); n = fwrite(fid, [1 -2 300], 'int16'); fwrite(fid, [0.5 2.25], 'double'); fwrite(fid, 'Hi'); fclose(fid);
         disp(n);
         fid = fopen(f, 'rb'); a = fread(fid, 3, 'int16'); disp(a'); b = fread(fid, [1 2], 'double'); disp(b);
         c = fread(fid, Inf, '*char'); disp(c); [z, cnt] = fread(fid); disp(cnt); fclose(fid);
         fid = fopen(f, 'w'); fwrite(fid, [255 256 -1], 'uint8'); fclose(fid);
         fid = fopen(f); disp(fread(fid)'); fclose(fid);"
    );
    assert_eq!(run(&src), "3\n     1    -2   300\n   0.5000   2.2500\nHi\n0\n   255   255     0\n");
}

#[test]
fn fscanf_sscanf_and_textscan() {
    let d = temp_dir("scan");
    let src = format!(
        "f = '{d}/n.txt'; fid = fopen(f, 'w'); fprintf(fid, '1 2 3\\n4 5 6\\n'); fclose(fid);
         fid = fopen(f); A = fscanf(fid, '%d', [3 Inf]); fclose(fid); disp(A');
         [v, c] = sscanf('3.5,4.5', '%f,%f'); disp(v'); disp(c);
         disp(sscanf('abc', '%s'));
         C = textscan(\"a,1\\nb,2\", '%s %f', 'Delimiter', ','); disp(C{{1}}{{2}}); disp(C{{2}}');"
    );
    assert_eq!(run(&src), "   1   2   3\n   4   5   6\n   3.5000   4.5000\n2\nabc\nb\n   1   2\n");
}

#[test]
fn save_and_load_text_format() {
    let d = temp_dir("save");
    let src = format!(
        "a = [1 2; 3 4]; s = 'hello'; z = 3 + 4i; k = 7; c = {{1, 'x'}}; st.p = 5;
         save('{d}/v.mat', 'a', 's', 'z', 'k', 'c', 'st');
         clear a s z k c st
         load('{d}/v.mat'); disp(a); disp(s); disp(imag(z)); disp(k); disp(c{{2}}); disp(st.p);
         S = load('{d}/v.mat', 'k'); disp(fieldnames(S));
         save {d}/w.txt k
         clear k
         load {d}/w.txt
         disp(k);
         m = [1.5 2; 3 4]; save('-ascii', '{d}/m.dat', 'm'); clear m
         load('{d}/m.dat'); disp(m); x = load('{d}/m.dat'); disp(size(x));"
    );
    assert_eq!(
        run(&src),
        "   1   2\n   3   4\nhello\n4\n7\nx\n5\n{\n  [1,1] = k\n}\n7\n   1.5000   2.0000\n   3.0000   4.0000\n   2   2\n"
    );
    assert!(std::fs::read_to_string(format!("{d}/v.mat")).unwrap().contains("# name: a\n# type: matrix\n# rows: 2\n# columns: 2\n"));
    assert_eq!(run_err(&format!("save('{d}/x.mat', 'nope')")), "save: no such variable 'nope'");
    assert_eq!(run_err(&format!("load('{d}/none.mat')")), format!("load: unable to find file {d}/none.mat"));
}

#[test]
fn delimited_files() {
    let d = temp_dir("dlm");
    let src = format!(
        "dlmwrite('{d}/a.csv', [1 2 3; 4 5 6]); disp(fileread('{d}/a.csv'));
         disp(dlmread('{d}/a.csv', ',', 1, 1));
         dlmwrite('{d}/a.csv', [7 8 9], '-append'); disp(size(csvread('{d}/a.csv')));
         dlmwrite('{d}/t.txt', [0.5 1], 'delimiter', '\\t', 'precision', '%.2f'); disp(fileread('{d}/t.txt'));
         csvwrite('{d}/c.csv', eye(2)); disp(csvread('{d}/c.csv'));
         disp(dlmread('{d}/a.csv', ',', 'B1..C2'));"
    );
    assert_eq!(
        run(&src),
        "1,2,3\n4,5,6\n\n   5   6\n   3   3\n0.50\t1.00\n\n   1   0\n   0   1\n   2   3\n   5   6\n"
    );
}

#[test]
fn cd_and_command_syntax() {
    let d = temp_dir("cd");
    std::fs::create_dir_all(format!("{d}/inner")).unwrap();
    std::fs::write(format!("{d}/inner/local_fn.m"), "function r = local_fn()\n  r = 7;\nend\n").unwrap();
    let src = format!(
        "old = cd('{d}/inner'); disp(local_fn()); cd ..
         x = 5; save cmd.txt x -ascii
         y = load('cmd.txt'); disp(y); delete cmd.txt
         mkdir made; disp(exist('made', 'dir')); rmdir made
         cd(old); dir = 3; disp(dir);"
    );
    let r = run_to_string(&src);
    std::env::set_current_dir(env!("CARGO_MANIFEST_DIR")).ok();
    assert_eq!(r.unwrap_or_else(|e| panic!("script failed: {e}")), "7\n5\n7\n3\n");
}

#[test]
fn paths_and_file_system() {
    let d = temp_dir("fs");
    let src = format!(
        "[p, n, e] = fileparts('/a/b/file.tar.gz'); printf('%s|%s|%s\\n', p, n, e);
         [p, n, e] = fileparts('noext'); printf('[%s|%s|%s]\\n', p, n, e);
         f = fullfile('a', 'b', 'c.m'); disp(strrep(f, filesep, '/'));
         disp(exist('{d}')); fid = fopen('{d}/x.txt', 'w'); fclose(fid);
         disp(exist('{d}/x.txt')); disp(exist('{d}/x.txt', 'file')); disp(exist('{d}/nope.txt'));
         disp(isfile('{d}/x.txt')); disp(isfolder('{d}')); disp(isdir('{d}/x.txt'));
         [ok, msg] = mkdir('{d}/sub'); disp(ok); disp(isfolder('{d}/sub'));
         copyfile('{d}/x.txt', '{d}/sub/y.txt'); disp(isfile('{d}/sub/y.txt'));
         L = dir('{d}/sub'); disp(numel(L)); disp(L(3).name); disp(L(3).isdir);
         movefile('{d}/sub/y.txt', '{d}/z.txt'); disp(isfile('{d}/z.txt'));
         delete('{d}/z.txt'); disp(isfile('{d}/z.txt'));
         [st, msg] = rmdir('{d}/sub'); disp(st); disp(isfolder('{d}/sub'));
         disp(is_absolute_filename('{d}')); disp(is_absolute_filename('rel/x'));
         setenv('RUSTMATIC_IO_TEST', 'abc'); disp(getenv('RUSTMATIC_IO_TEST')); unsetenv('RUSTMATIC_IO_TEST'); disp(isempty(getenv('RUSTMATIC_IO_TEST')));
         disp(ischar(version())); disp(ispc() + isunix() + ismac() >= 1); disp(nproc() >= 1);"
    );
    assert_eq!(
        run(&src),
        "/a/b|file.tar|.gz\n[|noext|]\na/b/c.m\n7\n2\n2\n0\n1\n1\n0\n1\n1\n1\n3\ny.txt\n0\n1\n0\n1\n0\n1\n0\nabc\n1\n1\n1\n1\n"
    );
}

#[test]
fn lazy_function_lookup_from_path() {
    let d = temp_dir("lazy");
    std::fs::write(format!("{d}/twice_it.m"), "function y = twice_it(x)\n  y = helper_sq(x) * 2;\nend\nfunction r = helper_sq(x)\n  r = x;\nend\n").unwrap();
    std::fs::write(format!("{d}/set_vars_script.m"), "zz = 41 + 1;\n").unwrap();
    let src = format!(
        "addpath('{d}'); disp(twice_it(21)); disp(exist('twice_it')); set_vars_script; disp(zz);
         rmpath('{d}'); disp(exist('set_vars_script'));"
    );
    assert_eq!(run(&src), "42\n2\n42\n0\n");
    assert_eq!(run_err("definitely_not_a_function_xyz(1)"), "'definitely_not_a_function_xyz' undefined");
}

#[test]
fn dates_and_times() {
    let src = "disp(datenum(2024, 1, 15)); disp(datestr(738000)); disp(datestr([2024 3 5 14 7 9], 'yyyy-mm-dd HH:MM:SS'));
               disp(datestr(datenum('2024-03-05', 'yyyy-mm-dd'), 1)); v = datevec('03/05/2024'); disp(v(1:3));
               [n, s] = weekday(738000); printf('%d %s\\n', n, s); disp(eomday(2024, 2)); disp(is_leap_year(1900));
               disp(datestr(addtodate(datenum(2024, 1, 31), 1, 'month'), 29)); c = clock(); disp(numel(c));
               disp(etime([2024 1 1 0 0 0], [2024 1 1 0 1 1.5])); disp(ischar(date()));";
    assert_eq!(
        run(src),
        "739266\n28-Jul-2020\n2024-03-05 14:07:09\n05-Mar-2024\n   2024      3      5\n3 Tue\n29\n0\n2024-03-02\n6\n61.500\n1\n"
    );
}

#[test]
fn transpiler_rejects_file_io() {
    let e = transpile_numeric("fid = fopen('x.txt', 'w');").unwrap_err();
    assert!(e.message.contains("fopen is not supported by the transpiler"), "{}", e.message);
    let e = transpile_numeric("x = 1;\nsave data.txt x").unwrap_err();
    assert!(e.message.contains("save is not supported"), "{}", e.message);
    // The dynamic backend handles file I/O through the runtime.
    assert!(rustmatic_script::transpile("x = 1;\nsave data.txt x").unwrap().contains("rt_command(\"save\""));
}
