#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "sink.hpp"

#if defined(_MSC_VER)
    #include <io.h>  // _isatty, _fileno
#else
    #include <sys/utsname.h>  // uname
    #include <unistd.h>  // isatty, fileno, gethostname
#endif

#if defined(__linux__)
    #include <sched.h>  // sched_getcpu
#endif

// =================================================================================================
//     File System
// =================================================================================================

// ------------------------------------------------------------------------
//     Path handling
// ------------------------------------------------------------------------

/**
 * @brief Get the parent directory of a given path @p p.
 */
inline std::filesystem::path parent_directory(std::filesystem::path p)
{
    namespace fs = std::filesystem;

    // If it's relative, anchor it to the current directory so canonical() works.
    if (p.is_relative()) {
        p = fs::current_path() / p;
    }

    // Normalizes ., .., symlinks if possible.
    auto canon = fs::weakly_canonical(p);

    return canon.parent_path();
}

/**
 * @brief Ensure that a given @p dir is a directory.
 *
 * If the path already exists, it checks that it is actually a directory, and throws otherwise.
 * If the path does not exist, the directory and its parents are created.
 */
inline std::filesystem::path ensure_output_dir(std::string const& dir)
{
    namespace fs = std::filesystem;
    fs::path p(dir);

    std::error_code ec;
    if (fs::exists(p, ec)) {
        if (!fs::is_directory(p, ec)) {
            throw std::runtime_error(
                "Output path exists but is not a directory: " + p.string()
            );
        }
    } else {
        if (!fs::create_directories(p, ec)) {
            throw std::runtime_error(
                "Failed to create output directory: " + p.string()
            );
        }
    }

    return p;
}

// ------------------------------------------------------------------------
//     File handling
// ------------------------------------------------------------------------

/**
 * @brief Load the lines in a file into a vector of strings.
 */
inline std::vector<std::string> load_lines(std::string const& path)
{
    std::ifstream in(path);
    if(!in) {
        throw std::runtime_error("load_lines() cannot open input file: " + path);
    }

    std::vector<std::string> lines;
    lines.reserve(1024); // arbitrary; grows automatically

    std::string line;
    while(std::getline(in, line)) {
        lines.push_back(line);
    }
    return lines;
}

/**
 * @brief Get the ofstream object to write to a given file path.
 */
inline std::ofstream get_ofstream( std::filesystem::path path, std::string filename )
{
    auto const target = path / filename;
    std::ofstream os(target.string());
    if (!os) {
        throw std::runtime_error("get_ofstream() cannot open output file: " + target.string());
    }
    return os;
}

/**
 * @brief Check if `stdout` is a terminal.
 */
inline bool stdout_is_terminal()
{
    #if defined(_MSC_VER)
        return _isatty(_fileno(stdout)) != 0;
    #else
        return isatty(fileno(stdout));
    #endif
}

// =================================================================================================
//     Build Info
// =================================================================================================

/**
 * @brief Print the benchmark-specific build settings that affect results, complementing the
 * platform and compiler info from fisk/util/cpu_runtime.hpp.
 */
inline void info_print_benchmark_build(std::ostream& os, std::string const& source_revision)
{
    os << "Benchmark build:\n";
    os << "  source     : " << source_revision << "\n";
    #if defined(FISK_BENCHMARK_ALIGN_CODE)
    os << "  code align : 64 (-falign-functions=64 -falign-loops=64)\n";
    #else
    os << "  code align : compiler default\n";
    #endif
    os << "  sink mode  : " << kSinkName << "\n";
}

// =================================================================================================
//     Host Info
// =================================================================================================

/**
 * @brief Print the machine that runs the benchmark: its host name and kernel, and on Linux its CPU
 * packages, NUMA nodes and transparent huge pages setting, as well as the Slurm job, if any.
 * Settings that the system does not have are left out; with MSVC, the whole section.
 */
inline void info_print_host(std::ostream& os)
{
    #if !defined(_MSC_VER)
        os << "Host:\n";
        char name[256] = {};
        if (gethostname(name, sizeof(name) - 1) == 0) {
            os << "  name       : " << name << "\n";
        }
        struct utsname uts;
        if (uname(&uts) == 0) {
            os << "  kernel     : " << uts.sysname << " " << uts.release << "\n";
        }

        #if defined(__linux__)
            namespace fs = std::filesystem;
            std::error_code ec;
            std::set<std::string> packages;
            for (auto const& entry : fs::directory_iterator("/sys/devices/system/cpu", ec)) {
                std::ifstream in(entry.path() / "topology" / "physical_package_id");
                std::string id;
                if (std::getline(in, id)) {
                    packages.insert(id);
                }
            }
            std::size_t nodes = 0;
            for (auto const& entry : fs::directory_iterator("/sys/devices/system/node", ec)) {
                auto const file = entry.path().filename().string();
                nodes += file.size() > 4 && file.compare(0, 4, "node") == 0;
            }
            if (!packages.empty()) {
                os << "  packages   : " << packages.size() << "\n";
            }
            if (nodes > 0) {
                os << "  numa nodes : " << nodes << "\n";
            }

            // The setting is the one in brackets, as in "always [madvise] never".
            std::ifstream thp_in("/sys/kernel/mm/transparent_hugepage/enabled");
            std::string thp;
            std::getline(thp_in, thp);
            auto const open = thp.find('[');
            auto const close = thp.find(']', open);
            if (open != std::string::npos && close != std::string::npos) {
                os << "  huge pages : " << thp.substr(open + 1, close - open - 1) << "\n";
            }
        #endif

        char const* job = std::getenv("SLURM_JOB_ID");
        char const* nodelist = std::getenv("SLURM_JOB_NODELIST");
        if (job) {
            os << "  slurm job  : " << job;
            if (nodelist) {
                os << " on " << nodelist;
            }
            os << "\n";
        }
    #else
        (void)os;
    #endif
}

// =================================================================================================
//     Power Info
// =================================================================================================

/**
 * @brief Print the power settings of Linux that set the clock speed of the CPU that runs the
 * benchmark, such as its frequency governor and turbo, and whether mains power is connected.
 * Settings that the system does not have are left out; on other systems, the whole section.
 */
inline void info_print_power(std::ostream& os)
{
    #if defined(__linux__)
        auto const read = [](std::filesystem::path const& path) {
            std::ifstream in(path);
            std::string line;
            std::getline(in, line);
            return line;
        };
        auto const print = [&](char const* name, std::string const& value) {
            if (!value.empty()) {
                os << "  " << name << " : " << value << "\n";
            }
        };

        int const cpu = sched_getcpu();
        std::filesystem::path const cpufreq =
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu < 0 ? 0 : cpu) + "/cpufreq";
        os << "Power:\n";
        os << "  cpu        : " << cpu << "\n";
        print("driver    ", read(cpufreq / "scaling_driver"));
        print("governor  ", read(cpufreq / "scaling_governor"));
        print("energy    ", read(cpufreq / "energy_performance_preference"));

        // Turbo is off with intel_pstate/no_turbo 1, else with cpufreq/boost 0.
        std::string turbo;
        auto const no_turbo = read("/sys/devices/system/cpu/intel_pstate/no_turbo");
        auto const boost = read("/sys/devices/system/cpu/cpufreq/boost");
        if (!no_turbo.empty()) {
            turbo = no_turbo == "1" ? "off" : "on";
        } else if (!boost.empty()) {
            turbo = boost == "1" ? "on" : "off";
        }
        print("turbo     ", turbo);
        print("profile   ", read("/sys/firmware/acpi/platform_profile"));

        // The power supplies of type Mains, such as the AC adapter of a laptop.
        std::error_code ec;
        std::filesystem::path const supplies = "/sys/class/power_supply";
        for (auto const& entry : std::filesystem::directory_iterator(supplies, ec)) {
            if (read(entry.path() / "type") == "Mains") {
                print("mains     ", read(entry.path() / "online") == "1" ? "online" : "offline");
            }
        }
    #else
        (void)os;
    #endif
}

// =================================================================================================
//     Clock Info
// =================================================================================================

/**
 * @brief Print the maximum clock of the CPU that runs the benchmark, as the OS reports it, which is
 * the max MHz of lscpu on Linux; n/a where the OS does not report it, such as on macOS.
 */
inline void info_print_clock_max(std::ostream& os)
{
    double mhz = 0.0;
    #if defined(__linux__)
        int const cpu = sched_getcpu();
        std::ifstream in(
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu < 0 ? 0 : cpu)
            + "/cpufreq/cpuinfo_max_freq"
        );
        double khz = 0.0;
        if (in >> khz) {
            mhz = khz / 1000.0;
        }
    #endif
    os << "  max        : ";
    if (mhz > 0.0) {
        os << mhz << " MHz (as reported by the OS)\n";
    } else {
        os << "n/a\n";
    }
}

/**
 * @brief Measure the effective clock of the CPU that runs the benchmark, and print it, in GHz,
 * after the @p label.
 *
 * The clock is the number of dependent 64-bit integer additions per second: they form one chain
 * through one register, and each takes one cycle on the CPUs that we benchmark, while the loop
 * counter and branch run alongside. The additions are inline asm, so that the compiler can neither
 * fold nor vectorize them, and add a register rather than an immediate, as some CPUs, such as
 * Intel Raptor Cove, resolve additions of small immediates at register renaming, several per
 * cycle. The chain runs for 0.2 s, long enough for a stable reading. Other architectures use the
 * same chain in C++, with an optimization barrier per addition; other compilers print n/a.
 */
inline void info_print_clock(std::ostream& os, std::string const& label)
{
    os << "  " << label << " : ";
    #if defined(__GNUC__) || defined(__clang__)
        using clock = std::chrono::steady_clock;
        std::size_t const iterations = 10000;
        std::uint64_t value = 0;
        std::uint64_t step = 1;
        asm volatile("" : "+r"(step));
        std::uint64_t adds = 0;
        double seconds = 0.0;
        auto const start = clock::now();
        do {
            for (std::size_t i = 0; i < iterations; ++i) {
                #if defined(__x86_64__)
                    asm volatile(".rept 100\n\tadd %1, %0\n\t.endr" : "+r"(value) : "r"(step));
                #elif defined(__aarch64__)
                    asm volatile(".rept 100\n\tadd %0, %0, %1\n\t.endr" : "+r"(value) : "r"(step));
                #else
                    for (std::size_t j = 0; j < 100; ++j) {
                        value += step;
                        asm volatile("" : "+r"(value));
                    }
                #endif
            }
            adds += 100 * iterations;
            seconds = std::chrono::duration<double>(clock::now() - start).count();
        } while (seconds < 0.2);
        char ghz[32];
        std::snprintf(ghz, sizeof(ghz), "%.3f", static_cast<double>(adds) / seconds / 1e9);
        os << ghz << " GHz (measured)\n";
    #else
        os << "n/a\n";
    #endif
}
