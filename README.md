# 2DSHM

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

项目仓库：[shanlyw/2DShapeMatch](https://github.com/shanlyw/2DShapeMatch)

C++17 二维轮廓方向匹配库，提取固定 1 倍增强 SHMF 路径。支持平移、旋转、多实例与全局极性反转，不公开尺度搜索或 SHMG 引擎。

## 环境与构建

Windows、MSVC x64、支持 AVX2 的 CPU、OpenMP 和自行安装的 OpenCV。仓库不包含 OpenCV 二进制。

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DOpenCV_DIR=C:/opencv/build/x64/vc15/lib
cmake --build build --config Release
```

将 OpenCV 的运行库目录加入 PATH，然后运行 `build/Release/shm2d_match.exe template.png scene.png`。安装使用 `cmake --install build --config Release --prefix package`。

## 接口

包含 `<shm2d/match.hpp>`，使用 `shm2d::Model::Build` 建模，再逐帧 `Match`。项目显示名称为 2DSHM；C++ 命名空间和导出宏使用 shm2d / SHM2D，因为标识符不能以数字开头。示例见 examples/match.cpp。输入为 Gray8；结果位置为裁剪模板中心，角度为图像坐标下顺时针角度，尺度固定为 1。默认全角、最低分0.8；返回成功但无结果是正常情况。

## 算法

模板逐层提取 Canny 轮廓和 Sobel 方向，搜索点预算64、复核点预算128（搜索点来自复核点，均非最低数量）；至少8个搜索特征使层可用。默认请求L2起搜，受实际可用层数限制。场景建立梯度金字塔，粗层使用量化方向响应、位置步长2和角度粗采样提候选，在候选附近补采样，逐层细化至L0。最后复核、ICP几何精修、重评分、备用轮廓核验及方向确认，再做最终分数过滤与重叠去重。

加速包括模板变换缓存、方向查表、批量访存、局部搜索和线程并行。同一Model的调用串行；不同模型由调用方管理生命周期。关闭极性会增加一次反相图搜索。有限候选和局部搜索可能漏检，不承诺穷举等价。

## 范围与目录

- include/shm2d：固定尺度公开接口。
- src/engines/shmf.cpp、ShmfModel.h：增强匹配封装。
- src/engines/shmf：该入口编译所需的内部依赖闭包。
- src/tool：通用评分、金字塔、轮廓、方向确认和去重。

未带入其他引擎实现、原仓库Git历史、数据集、历史报告或第三方二进制。为保护既有算法行为，内部依赖闭包仍保留原有通用尺度辅助代码，但公开入口只传入[1,1]，没有尺度搜索接口。这是固定尺度产品入口提取，不是将内部每一段通用尺度数学代码物理删除。

## 许可证

本项目采用 [MIT License](LICENSE)，版权声明为 `Copyright (c) 2026 shanlyw`。

允许使用、复制、修改、分发及商业使用，也允许集成到闭源产品；分发本软件副本或实质性部分时，须保留版权声明和许可证声明。本软件按原样提供，不作任何担保，完整条款见 LICENSE。

OpenCV 等第三方依赖遵循各自的许可证，MIT 许可证不替代第三方许可及其声明。

## 本次验证

MSVC 19.40 x64 Release、OpenCV 4.5.0、OpenMP 构建通过，产出DLL与命令行示例。内部验收模板自匹配输出中心(96,96)、角度0度、分数1；另一场景接口调用成功但无检测。未携带验收图像，也未完成与原库的全量逐字段等价回归，历史性能不能直接作为本提取版实测。

