# workflow_report.jl
#
# Compiles report.jmd to a self-contained HTML file with Weave.jl, then prints a PDF from that HTML with
# a headless Chrome or Edge when one is installed.
#
# Prerequisites:
#   HTML: no external dependencies — always works
#   PDF:  Chrome, Chromium or Edge (found in the usual install locations or on PATH). Weave's own
#         md2pdf route has failed since the Markdown standard library changed (a MethodError in
#         Markdown.latexinline), so it is no longer tried.
#
# Run the traces and group workflows first so the report has data to display.

using Weave, Dates, Base64

# a Chrome-family browser that can print to PDF, or nothing
function chrome_executable()
    for c in ("C:/Program Files/Google/Chrome/Application/chrome.exe",
              "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
              "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
              "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
              "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
              "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe")
        isfile(c) && return c
    end
    for n in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge")
        p = Sys.which(n)
        p === nothing || return p
    end
    nothing
end

# Print `html_path` to `pdf_path`. The page typesets its equations with MathJax after it loads, so the
# browser is given a virtual time budget to let that finish before printing. Works on a copy in a
# temporary directory (a UNC or WSL path is awkward to turn into a file URL).
function html_to_pdf(html_path, pdf_path)
    exe = chrome_executable()
    if exe === nothing
        @warn "No Chrome, Chromium or Edge found: open the HTML in a browser and print it to PDF."
        return false
    end
    dir = mktempdir()
    try
        page = joinpath(dir, "report.html"); out = joinpath(dir, "report.pdf")
        cp(html_path, page)
        url = "file:///" * replace(page, "\\" => "/")
        args = ["--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=120000",
                "--run-all-compositor-stages-before-draw", "--user-data-dir=" * joinpath(dir, "profile"),
                "--print-to-pdf=" * out, url]
        run(Cmd([exe; args]))
        isfile(out) || return false
        cp(out, pdf_path; force=true)
        return true
    catch e
        @warn "PDF printing failed: $e"
        return false
    finally
        rm(dir; recursive=true, force=true)
    end
end

# Figures included in report.jmd with Markdown image links would be broken once the HTML sits in
# Notebook/ or is sent to someone: embed them, so the report is a single self-contained file.
function inline_report_images!(html_path)
    html = read(html_path, String)
    html = replace(html, r"src=\"report_images/[^\"]+\.png\"" => function (m)
        file = joinpath(pwd(), m[6:end-1])
        isfile(file) ? "src=\"data:image/png;base64," * base64encode(read(file)) * "\"" : String(m)
    end)
    write(html_path, html)
end

function main_report(; format::Symbol = :auto)
    println("\n--- Starting: Report Generation ---")

    input_jmd  = joinpath(pwd(), "report.jmd")
    date_str   = Dates.format(now(), "yyyy-mm-dd_HHMMSS")

    if !isfile(input_jmd)
        error("report.jmd not found in $(pwd()). Run from the project root.")
    end

    # Check whether workflow results exist so the user gets a useful warning.
    group_csv = joinpath(pwd(), "Parameter_Files", "Group_Trace", "latest", "All_sim_data.csv")
    trace_dir = joinpath(pwd(), "Parameter_Files", "Trace", "latest")
    if !isfile(group_csv)
        @warn "Group analysis results not found at $group_csv.\n" *
              "Run `julia main.jl --workflow group` first for the full report.\n" *
              "The report will compile but statistical sections will be skipped."
    end
    if !isdir(trace_dir) || isempty(readdir(trace_dir))
        @warn "Individual trace results not found in $trace_dir.\n" *
              "Run `julia main.jl --workflow traces` first."
    end

    out_path_html = joinpath(pwd(), "Notebook", "AP_Model_Report_$(date_str).html")
    out_path_pdf  = joinpath(pwd(), "Notebook", "AP_Model_Report_$(date_str).pdf")
    println("\nCompiling to HTML: $out_path_html")
    try
        weave(input_jmd, doctype="md2html", out_path=out_path_html)
        inline_report_images!(out_path_html)
        println("\nHTML report saved to: $out_path_html")
        println("Printing the PDF with a headless browser ...")
        if html_to_pdf(out_path_html, out_path_pdf)
            println("PDF report saved to: $out_path_pdf")
        end
    catch e
        println("\nHTML Report compilation failed:")
        showerror(stdout, e, catch_backtrace())
    end
end
