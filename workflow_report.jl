# workflow_report.jl
#
# Compiles report.jmd to PDF (preferred) or HTML (fallback) using Weave.jl.
#
# Prerequisites:
#   PDF:  pdflatex/lualatex must be on PATH (sudo apt install texlive-full)
#         Pandoc must be on PATH (sudo apt install pandoc)
#   HTML: no external dependencies — always works
#
# Run the traces and group workflows first so the report has data to display.

using Weave, Dates, Base64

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

    # Always compile PDF first, then HTML
    out_path_pdf = joinpath(pwd(), "Notebook", "AP_Model_Report_$(date_str).pdf")
    println("Compiling to PDF: $out_path_pdf")
    try
        weave(input_jmd, doctype="md2pdf", out_path=out_path_pdf)
        println("\nPDF report saved to: $out_path_pdf")
    catch e
        @warn "PDF compilation failed (LaTeX error?).\n$e"
    end

    out_path_html = joinpath(pwd(), "Notebook", "AP_Model_Report_$(date_str).html")
    println("\nCompiling to HTML: $out_path_html")
    try
        weave(input_jmd, doctype="md2html", out_path=out_path_html)
        inline_report_images!(out_path_html)
        println("\nHTML report saved to: $out_path_html")
        println("Open in a browser or convert to PDF with:")
        println("  chromium --headless --print-to-pdf=$out_path_html $out_path_html")
    catch e
        println("\nHTML Report compilation failed:")
        showerror(stdout, e, catch_backtrace())
    end
end
