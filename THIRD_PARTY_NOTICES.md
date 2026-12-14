# Third-party notices

Token Trail compiles these pinned dependencies directly into its native server
executable. The license files are retained beside the vendored sources and
must accompany distributions as required by their terms.

| Dependency | Version / commit | License file |
| --- | --- | --- |
| [cJSON](https://github.com/DaveGamble/cJSON) | 1.7.19 / `c859b25da02955fef659d658b8f324b5cde87be3` | `src\vendor\cjson\LICENSE` (MIT) |
| [utf8proc](https://github.com/JuliaStrings/utf8proc) | 2.1.1 / `d688ac122660e465dc65c8eb7b1c2444fcd52829` | `src\vendor\utf8proc\LICENSE.md` (MIT and Unicode data notices) |
| [Oniguruma](https://github.com/kkos/oniguruma) | 6.9.10 / `4ef89209a239c1aea328cf13c05a2807e5c146d1` | `src\vendor\oniguruma\COPYING` (BSD-2-Clause) |
| [CivetWeb](https://github.com/civetweb/civetweb) | 1.16 / `d7ba35bbb649209c66e582d5a0244ba988a15159` | `src\vendor\civetweb\LICENSE.md` (MIT) |

utf8proc uses Unicode 9.0 data to match the pinned tokenizer. Its data and
Unicode license notices have not been changed. Oniguruma's checked-in
`config.h` describes the Windows x64 configuration used by this project.

CivetWeb includes the local changes recorded in
`src\vendor\civetweb\patches\civetweb-read-deadlines.patch`: monotonic request-input
deadlines, bounded Windows receive cleanup, and timeout/oversize reporting.
These changes are already applied to `src\vendor\civetweb\src\civetweb.c` and
`src\vendor\civetweb\include\civetweb.h`; no patch tool is needed during a build.
TLS, CGI, static-file serving, IPv6, the C++ wrapper, and optional scripting,
compression, and database libraries are not enabled.

## Model Monitor

The optional .NET Model Monitor application restores
[Microsoft.Diagnostics.Tracing.TraceEvent 4.0.2](https://www.nuget.org/packages/Microsoft.Diagnostics.Tracing.TraceEvent/4.0.2)
from NuGet under the [MIT license](https://licenses.nuget.org/MIT).
Its source is maintained in [Microsoft/perfview](https://github.com/microsoft/perfview).
This dependency and its transitive dependencies are not vendored into the
native server. Retain the applicable package copyright, license and third-party
notices when redistributing Model Monitor and its dependencies.

## CUDA, MSVC, and NVTX

CUDA and MSVC are separately installed toolchains, not vendored source.
Distribution must respect their applicable runtime and toolchain terms.

The NVTX 3 headers are supplied by the CUDA Toolkit and identify their license
as **Apache-2.0 WITH LLVM-exception**. No separate NVTX library or legacy
`nvToolsExt` DLL is bundled. Retain the applicable toolkit/NVTX notices when
distributing enabled binaries.

- https://nvidia.github.io/NVTX/
- https://spdx.org/licenses/Apache-2.0.html
- https://spdx.org/licenses/LLVM-exception.html

## Model

[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) at revision
`c1899de289a04d12100db370d81485cdf75e47ca` is Apache-2.0 licensed.
Prepared assets retain the upstream `LICENSE` and `README.md` in the model
directory. With-model release ZIPs include these original assets and their verification
manifest under `models\Qwen3-0.6B`. They are excluded from Git, not converted
or relicensed. The model's Apache 2.0 license is separate from Token Trail's
MIT license.
