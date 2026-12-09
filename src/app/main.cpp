#include "app/cli.h"

#include <windows.h>

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    ::SetConsoleOutputCP(CP_UTF8);
    ::SetConsoleCP(CP_UTF8);

    q4::CliOptions opts;
    q4::Status st = q4::parse_cli_args(argc, argv, opts);
    if (!st.is_ok()) {
        std::fprintf(stderr, "Error: %s\n\n", st.message().c_str());
        q4::print_cli_usage(argc > 0 ? argv[0] : "q4engine.exe");
        return 1;
    }

    if (opts.mode == q4::RunMode::Help) {
        q4::print_cli_usage(argc > 0 ? argv[0] : "q4engine.exe");
        return 0;
    }

    return q4::run_cli(opts);
}
