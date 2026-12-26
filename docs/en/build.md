# Source Code Build

<!-- md-trans-meta sourceCommit=138c3d1933fe45d2acb23dcd8057fea0c5617d74 translatedAt=2026-12-08T03:09:35.082Z pushedAt=2026-12-21T10:26:27.368Z nl=2 -->

## Environment Setup
 
Before compiling the source code, complete the basic environment setup first. For details, see [Quick Installation](quick_install.md).

Source code compilation must also meet the following toolchain requirements (checked by the dependent cann/cmake master-059 build framework):

- gcc version 7.3.0 or later;
- `patch` and `python3` must be executable in PATH.

## Source Code Compilation

### Downloading the Source Code

Developers can download the source code of this repository by running the following command:

   ```bash
   # Download the project source code, using the master branch as an example. 
   git clone https://gitcode.com/cann/amct.git 
   ``` 

### Compilation

Go to the project root directory and run the following compilation command to generate the **amct_pytorch** installation package:

```bash
bash build.sh --torch
```

After successful compilation, `amct_pytorch-${version}-py3-none-linux_${arch}.tar.gz` is generated in the **build_out** directory under the project root directory.

- **${version}** indicates the version number.
- **${arch}** indicates the CPU architecture, such as **aarch64** and **x86_64**.

For more features, visit https://hiascend.com/document/redirect/CannCommunityToolAmct.

### Offline Compilation

If your compilation environment cannot access the network, you can first execute the script in an online environment to download all third-party components required for compiling amct_pytorch with one click, and then copy the entire directory to the offline environment:

```bash
bash download_3rd_party.sh
# Or Specify the Download Directory
bash download_3rd_party.sh --3rd_party third_party
```

Note:

- When no parameter is specified, regardless of the directory where the script is executed, the default download location is the `third_party` directory of the repository root; third-party component archives are stored directly in this directory, and all patches are stored in its `patch` subdirectory.
- Each file is verified by SHA256; existing caches are verified first, and if consistent, the download is skipped, otherwise the file is re-downloaded; if download or verification fails, the script returns a non-zero exit code.
- The download URLs and SHA256 values are consistent with the corresponding definitions in [cann/cmake master-059](https://gitcode.com/cann/cmake/tree/master-059/third_party), covering only the third-party components actually referenced by the amct build (cann-cmake itself, protobuf, abseil-cpp, and their CVE patches); the remaining patches are obtained together with `cmake-master-059.tar.gz`, and the download URLs and SHA256 values are fixed in `download_3rd_party.sh`. If you download from other addresses, ensure that the version numbers and SHA256 values are consistent.
- The offline process in this section applies to `--torch` (amct_pytorch package) and `-u` (unit test) compilation. `--pkg` (full package) additionally executes `install_graph.sh` to download the amct-graph binary package online, which is not yet within the scope of offline download; to execute `--pkg` offline, download the package in advance in an online environment and place it at `<repository root>/build/cann-amct-graph_9.2.0_linux-<arch>.tar.gz` according to the search rules of `install_graph.sh` (`<arch>` is the CPU architecture, such as x86_64 or aarch64). During the build, this file is reused with priority and no network access is performed.

After the download is complete, point `--cann_3rd_lib_path` to the same directory at compile time:

```bash
bash build.sh --torch --cann_3rd_lib_path=third_party
```

### Local Verification

Use the test cases in the **tests** directory for local verification:

- Install dependencies.

  ```bash
  # Install test dependencies.
  pip3 install pytest-cov
  ```

- Run the test cases:

  ```bash
  bash build.sh -u
  ```

  For more execution options, use **-h**:

  ```bash
  bash build.sh -h
  ```

### Dependent Open-Source Third-Party Software

The following table lists the third-party open-source software that AMCT depends on at compile time:

| Open-Source Software | Version | Download URL |
|---|---|---|
| protobuf | 25.1 | [protobuf-25.1.tar.gz](https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/protobuf/protobuf-25.1.tar.gz) |
| abseil-cpp | 20230802.1 | [abseil-cpp-20230802.1.tar.gz](https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/abseil-cpp/abseil-cpp-20230802.1.tar.gz) |
| abseil-cpp patch | 20230802.1-h0 | [patch/backport-CVE-2025-0838.patch](https://gitcode.com/cann-src-third-party/abseil-cpp/releases/download/20230802.1-h0/backport-CVE-2025-0838.patch) |
| cann-cmake | master-059 | [cmake-master-059.tar.gz](https://raw.gitcode.com/cann/cmake/archive/refs/heads/master-059.tar.gz) |

> [!NOTE] Note
> The remaining patches required for protobuf compilation, such as `protobuf_25.1_change_version.patch`, `protobuf-hide_absl_symbols.patch`, and `fix-gcc15-gcc16-container-memory-cstdint.patch`, are included in the `third_party/patch` directory of cann-cmake and are obtained together with `cmake-master-059.tar.gz`. No separate download is required.

### Installation and Uninstallation

- Install the installation package generated in the [Compilation](#compilation) phase. (If the installation user is **root**, remove **--user** from the installation command.)

  ```bash
  pip3 install build_out/amct_pytorch-${version}-py3-none-linux_${arch}.tar.gz --user
  ```

  > [!NOTE] Note
  > If you perform installation with `--no-build-isolation`, pip does not automatically install the build dependencies. Run `pip install wheel` first, and then append `--no-build-isolation` to the installation command above. Otherwise, the error "error: invalid command 'bdist_wheel'" may occur.

- Uninstall the package.

  ```bash
  pip3 uninstall amct_pytorch
  ```

 After the installation is complete, you can run samples by referring to [Sample Running](../../examples/README.md).
