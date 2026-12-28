# TROP-NWM 文档

## 概述

TROP-NWM 从三维数值天气模式（NWM）数据计算天顶对流层延迟（ZTD）。

### 输入数据

<table>
  <tr><th>类别</th><th>变量</th><th>ERA5 变量名</th><th>HRES / ENS 变量名</th><th>GFS 变量名</th><th>要求</th></tr>
  <tr><td rowspan="3">Pressure level</td><td>温度（K）</td><td><code>t</code></td><td><code>t</code></td><td><code>t</code></td><td rowspan="3">必需</td></tr>
  <tr><td>比湿（kg/kg）</td><td><code>q</code></td><td><code>q</code></td><td><code>q</code></td></tr>
  <tr><td>位势（m²/s²）或位势高度（m）</td><td><code>z</code></td><td><code>gh</code></td><td><code>gh</code></td></tr>
  <tr><td rowspan="2">Single level</td><td>地面气压（Pa）</td><td><code>sp</code></td><td><code>sp</code></td><td><code>sp</code></td><td rowspan="2">可选，用于<a href="#比湿修正">比湿修正</a></td></tr>
  <tr><td>整层水汽总量（kg/m²）</td><td><code>tcwv</code></td><td><code>tcwv</code></td><td><code>pwat</code></td></tr>
</table>

各数据源的气压层数和下载地址如下：

| 数据源 | 气压层数 | 下载 |
|------|------|------|
| ERA5 | 37 | [Pressure level](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels)、[Single level](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) |
| HRES / ENS | 14 | [ECMWF 公开数据](https://www.ecmwf.int/en/forecasts/datasets/open-data) |
| GFS | 33 | [NOMADS](https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl) |

---

## ZTDNWMGenerator

### 构造函数

```python
ZTDNWMGenerator(
    nwm_pressure_level_path,
    location=None,
    *,
    nwm_single_level_path=None,
    output_mode="point",
    horizontal_interpolation_method="linear",
    egm_type="egm96-5",
    tcwv_humidity_correction=True,
    refractive_index_constants="aparicio2026",
    integration_level="pressure",
    resample_h=(None, None, 50),
    n_jobs=-1,
    time_batch_size=None,
    progress_mode="rich",
)
```

### 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `nwm_pressure_level_path` | str / Path | 必需 | NWM pressure level 数据文件路径 |
| `nwm_single_level_path` | str / Path | `None` | NWM single level 数据文件路径，用于比湿修正。`nwm_pressure_level_path` 的文件已包含这些变量时不需要 |
| `location` | DataFrame | `None` | 需要计算 ZTD 的位置，包含 `site`（名称）、`lat`（纬度，°）、`lon`（经度，°）和 `alt`（椭球高，m）四列。为 `None` 时计算 NWM 各网格点的 ZTD 垂直剖面 |
| `output_mode` | str | `"point"` | 输出形式：`"point"` 输出给定高程处的 ZTD，`"vertical_profile"` 输出 ZTD 垂直剖面（详见 [run()](#run)） |
| `horizontal_interpolation_method` | str | `"linear"` | 水平插值方法（详见[气象参数水平插值](#气象参数水平插值)），传递给 `scipy.interpolate.RegularGridInterpolator` |
| `egm_type` | str | `"egm96-5"` | 大地水准面模型（详见[高程系统转换](#高程系统转换)）：`"egm96-5"` 或 `"egm2008-1"` |
| `tcwv_humidity_correction` | bool | `True` | 是否用 `tcwv` 修正比湿（详见[比湿修正](#比湿修正)）。缺少地面气压或整层水汽总量时不修正 |
| `refractive_index_constants` | str / tuple | `"aparicio2026"` | 折射率常数及对应的公式：`"aparicio2026"`、`"rueger2002"` 或自定义常数 `(k1, k2, k3)`（详见[大气折射率](#大气折射率)） |
| `integration_level` | str | `"pressure"` | 数值积分所用的垂直层：`"pressure"` 为气压层，`"height"` 为等间距高度层（详见[数值积分与边界条件](#数值积分与边界条件)） |
| `resample_h` | tuple | `(None, None, 50)` | 设置 `integration_level="height"` 时使用的高度网格，依次为最低高度、最高高度和间隔（m）。最低或最高高度为 `None` 时由数据自动确定（详见[气象参数垂直插值和外推](#气象参数垂直插值和外推)） |
| `n_jobs` | int | `-1` | 并行线程数，`-1` 使用全部 CPU |
| `time_batch_size` | int / None | `None` | 设置后按此大小分批处理时间维度，降低内存峰值 |
| `progress_mode` | str | `"rich"` | 进度显示模式：`"rich"`（动态显示）或 `"simple"`（日志输出） |

### run()

执行 ZTD 计算流程。

返回 `DataFrame`。返回内容由参数 `output_mode` 决定：

- `output_mode="point"`：返回 `location` 中经纬度、高度位置的 ZTD：

| 列名 | 类型 | 说明 |
|------|------|------|
| `time` | datetime64 | 时间戳 |
| `site` | str | 位置名 |
| `ztd` | float | 天顶对流层延迟（mm） |

- `output_mode="vertical_profile"`：返回 `location` 经纬度位置的 ZTD 垂直剖面：

| 列名 | 类型 | 说明 |
|------|------|------|
| `time` | datetime64 | 时间戳 |
| `site` | str | 位置名 |
| `h` | float | `integration_level` 对应高度层的椭球高（m） |
| `ztd` | float | 天顶对流层延迟（mm） |

如果输入的 NWM 数据包含多个集合成员，`DataFrame` 额外附带 `number` 列，表示集合成员编号。

---

## 计算方法

ZTD 按以下步骤依次计算。

### 气象参数水平插值

将 NWM 网格上的气象变量水平插值到 `location` 指定的经纬度。插值方法由参数 `horizontal_interpolation_method` 设置，默认 `"linear"` 为双线性插值。其他可选方法（如 `"cubic"`）见 `scipy.interpolate.RegularGridInterpolator`。

### 高程系统转换

将 NWM 位势转换为椭球高。转换路径为：

$$
\Phi \text{ (位势)} \to H_{gp} \text{ (位势高度)} \to H \text{ (正高)} \to h \text{ (椭球高)}
$$

| 符号 | 名称 | 单位 | 说明 |
|------|------|------|------|
| $\Phi$ | 位势 | m^2/s^2 | NWM 原始变量 `z` |
| $H_{gp}$ | 位势高度 | m | IFS 定义 $H_{gp} = \Phi / g_0$ |
| $H$ | 正高 | m | 相对于大地水准面 |
| $h$ | 椭球高 | m | 相对于 WGS84 椭球面 |

**第一步**：位势转位势高度（ECMWF, 2021）：

$$
H_{gp} = \frac{\Phi}{g_0}
$$

**第二步**：位势高度转正高（Mahoney, 2001）：

$$
H = \frac{R(\varphi) \cdot H_{gp}}{\dfrac{g(\varphi)}{g_0} \cdot R(\varphi) - H_{gp}}
$$

其中：

$$
g(\varphi) = g_e \cdot \frac{1 + k \sin^2\varphi}{\sqrt{1 - e^2 \sin^2\varphi}}, \quad R(\varphi) = \frac{a}{1 + f + m - 2f \sin^2\varphi}
$$

| 常数 | 值 | 描述 | 来源 |
|------|------|------|------|
| $g_0$ | 9.80665 m/s^2 | WMO 标准重力 | ECMWF (2021) |
| $g_e$ | 9.7803253359 m/s^2 | WGS84 赤道重力 | Mahoney (2001) |
| $k$ | 1.931853 x 10^-3 | Somigliana 常数 | Mahoney (2001) |
| $e$ | 0.081819 | WGS84 第一偏心率 | Mahoney (2001) |
| $a$ | 6378137.0 m | WGS84 长半轴 | Mahoney (2001) |
| $f$ | 0.003352811 | WGS84 地球扁率 | Mahoney (2001) |
| $m$ | 0.003449787 | WGS84 重力比 | Mahoney (2001) |

**第三步**：正高转椭球高：

$$
h = H + N
$$

其中 $N$ 为大地水准面差距，由参数 `egm_type` 指定的模型计算。默认 `egm_type="egm96-5"`（EGM96），与 ECMWF IFS 模式定义一致。

### 水汽压计算

使用比湿 $q$ 和气压 $p$ 计算水汽压 $e$：

$$
e = \frac{q \cdot p}{\epsilon + (1 - \epsilon) \cdot q}
$$

其中 $\epsilon = R_d / R_v \approx 0.622$（干空气与水汽气体常数比）。

### 比湿修正

由模式层数据计算 ZTD 精度最高，但模式层数据量大，公开产品大多只提供由模式层插值得到的气压层数据：ERA5 为 37 层，GFS 为 33 层，HRES 和 ENS 仅 14 层。层数较少时，气压层数据不能准确反映比湿的垂直变化，湿延迟的误差随之增大。

`tcwv` 由模式对全部模式层的比湿积分得到，不受气压层数影响。湿延迟与水汽总量近似成正比（Bevis et al., 1994），因此用 `tcwv` 修正气压层的比湿。

设置 `tcwv_humidity_correction=True`（默认）且提供 `sp` 和 `tcwv` 时执行比湿修正：将各气压层的比湿 $q$ 乘以同一系数，使水汽总量等于 `tcwv`（Turner et al., 2003）：

$$
q' = q \cdot \frac{\text{tcwv}}{\text{PWV}}, \quad \text{PWV} = \frac{1}{g_0} \int_0^{p_s} q \thinspace dp
$$

其中 $q'$ 为修正后的比湿，PWV 为由气压层比湿积分得到的水汽总量， $p_s$ 为地面气压 `sp`。

下表以 ERA5 模式层数据计算的 ZTD 为参考，给出欧洲约 3000 站 2026 年 7 月 7 个时次的均方根误差。参考值由 137 个模式层的温度、比湿和位势逐层积分得到，各层气压由地面气压和静力平衡方程计算。14 层取自 ERA5 的 37 个气压层，与 HRES 和 ENS 的气压层相同。结果显示，比湿修正可以在气压层分辨率不足时提高精度。

| 气压层数 | 修正前 | 修正后 |
|------|------|------|
| 14 | 5.6 mm | 1.1 mm |
| 37 | 1.2 mm | 0.8 mm |

下表以 GNSS ZTD（内华达大地测量实验室，NGL）为参考，给出 ENS 控制预报在分析时刻（每天 00、12 UTC）的 ZTD 误差（mm）。结果显示，除日本 1 月没有变化外，比湿修正使 RMSE 降低 7%–24%，八组平均降低 12%。

| 地区 | 月份 | 站数 | RMSE 修正前 | RMSE 修正后 | RMSE 变化 |
|------|------|------|------|------|------|
| 欧洲 | 1 月 | 2967 | 5.9 | 5.5 | −8% |
| 欧洲 | 7 月 | 2910 | 10.1 | 8.8 | −14% |
| 美国 | 1 月 | 3216 | 6.6 | 5.7 | −15% |
| 美国 | 7 月 | 3288 | 15.9 | 14.6 | −8% |
| 日本 | 1 月 | 1300 | 6.9 | 6.9 | 0% |
| 日本 | 7 月 | 1295 | 13.7 | 12.7 | −7% |
| 澳大利亚 | 1 月 | 650 | 12.8 | 10.7 | −17% |
| 澳大利亚 | 7 月 | 647 | 8.5 | 6.4 | −24% |

### 气象参数垂直插值和外推

气象参数 $(T, p, e)$ 可以从气压层插值或外推至任意高度 $h_k$。

**插值**（ $h_k \ge h_{bottom}$）：

- 气压 $p$ 和水汽压 $e$ 随高度呈指数变化，采用对数线性插值
- 温度 $T$ 随高度近似线性变化，采用线性插值

**外推**（ $h_k$ 低于模型底层高度 $h_{bottom}$）：

水汽压保持定值：

$$
e = e_{bottom}
$$

温度采用标准递减率 6.5 K/km（WMO, 2024）：

$$
T = T_{bottom} + 0.0065 \cdot (h_{bottom} - h_k)
$$

气压采用虚温气压计公式（WMO, 2024）：

$$
p = p_{bottom} \cdot \exp\left(\frac{g_0 \cdot (h_{bottom} - h_k)}{R_d \cdot T_{mv}}\right)
$$

其中虚温：

$$
T_{mv} = 0.5(T_{bottom} + T) + 0.12 \cdot e_{bottom}
$$

### 大气折射率

计算 ZTD 时，将大气折射率 $N$ 分为静力学分量 $N_h$ 和非静力学（湿）分量 $N_w$（Davis et al., 1985）：

$$
N = N_h + N_w
$$

静力学分量 $N_h$ 定义为湿空气总密度 $\rho_m$ 与干空气单位密度折射率的乘积，即把水汽也按相同密度的干空气计算。在静力平衡条件下， $\rho_m$ 沿高度的积分由气压决定，因此 $N_h$ 产生的延迟可以由气压准确计算。湿分量 $N_w$ 定义为 $N$ 与 $N_h$ 之差，即水汽的折射率与相同密度干空气的折射率之差，由水汽压 $e$ 和温度 $T$ 计算。

干空气、水汽和湿空气的密度由理想气体状态方程计算：

$$
\rho_d = \frac{p - e}{R_d T}, \quad \rho_w = \frac{e}{R_v T}, \quad \rho_m = \rho_d + \rho_w
$$

其中 $R_d = 287.0597$ J/(kg K) 和 $R_v = 461.5250$ J/(kg K) 分别为干空气和水汽的气体常数（ECMWF, 2021）。

$N_h$ 和 $N_w$ 有以下计算公式，通过参数 `refractive_index_constants` 选择：

| 设置 | 公式 |
|------|------|
| `refractive_index_constants="aparicio2026"`（默认） | [Aparicio (2026)](#aparicio-2026) |
| `refractive_index_constants="rueger2002"` | [Rueger (2002)](#rueger-2002) |
| `refractive_index_constants=(k1, k2, k3)` | [自定义常数](#自定义常数) |

#### Aparicio (2026)

设置 `refractive_index_constants="aparicio2026"`（默认）时使用。

气体的折射率由分子在电磁场中的极化引起，与密度近似成正比。因此，该公式直接由干空气和水汽的密度计算折射率：

$$
N = c \thinspace (A_d \rho_d + A_w \rho_w)
$$

其中 $A_d$ 和 $A_w$ 为干空气和水汽单位密度的折射率（m^3/kg），由实验室测量确定，随温度变化：

$$
A_d = 222.662 + 0.097 \tau, \quad A_w = 6703.5 + 6393.5 \tau, \quad \tau = \frac{273.15}{T} - 1
$$

$c$ 为密度较大时偏离正比关系的修正，在地面附近约为 1.00005：

$$
c = 1 + \frac{10^{-6}}{6} (A_d \rho_d + A_w \rho_w)
$$

将 $\rho_d = \rho_m - \rho_w$ 代入，得到静力学分量和湿分量：

$$
N_h = c A_d \rho_m, \quad N_w = c (A_w - A_d) \rho_w
$$

#### Rueger (2002)

设置 `refractive_index_constants="rueger2002"` 时使用。

该公式由气压、水汽压和温度计算折射率：

$$
N = k_1 \frac{p - e}{T} + k_2 \frac{e}{T} + k_3 \frac{e}{T^2}
$$

三项依次为干空气的贡献、水汽分子诱导偶极矩的贡献和水汽分子永久偶极矩的贡献。常数由实验测定：

| 常数 | 值 | 单位 | 来源 |
|------|------|------|------|
| $k_1$ | 77.689 | K/hPa | Rueger (2002) |
| $k_2$ | 71.2952 | K/hPa | Rueger (2002) |
| $k_3$ | 375463 | K^2/hPa | Rueger (2002) |

静力学分量和湿分量为：

$$
N_h = \tilde{k}_1 \left( \frac{p - e}{T} + \frac{R_d}{R_v} \frac{e}{T} \right) = \tilde{k}_1 R_d \thinspace \rho_m
$$

$$
N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - \tilde{k}_1 \frac{R_d}{R_v}
$$

其中 $\tilde{k}_1 = k_1 Z_d$。 $k_1$ 由真实空气测得，而本程序按理想气体计算密度，因此乘以干空气的压缩因子 $Z_d$（Healy, 2009）。 $Z_d = 1 / 1.000588$，由 Owens (1967) 的公式在标准状态（1013.25 hPa，273.15 K）下求得（Kleijer, 2004，式 4.31）。

#### 自定义常数

设置 `refractive_index_constants=(k1, k2, k3)` 时使用。公式与 Rueger (2002) 相同，但不修正 $k_1$，即 $\tilde{k}_1 = k_1$。

```python
# 例：使用 Bevis et al. (1994) 的常数 (k1, k2, k3)
custom = (77.60, 70.40, 373900.0)
zg = ZTDNWMGenerator(nwm_pressure_level_path="data.nc", location=loc, refractive_index_constants=custom)
```

### 数值积分与边界条件

ZTD 由模型层内的数值积分和模型顶层以上的边界条件两部分组成：

$$
\text{ZTD}(h) = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top}
$$

数值积分在哪种垂直层上进行，由参数 `integration_level` 设置：

| 设置 | 积分方法 |
|------|------|
| `integration_level="pressure"`（默认） | [对气压积分](#对气压积分) |
| `integration_level="height"` | [对高度积分](#对高度积分) |

部分产品（如 MERRA-2）将低于地面的气压层设为缺测值（NaN）。此时程序给出警告，并按[气象参数垂直插值和外推](#气象参数垂直插值和外推)中的外推方法，由最低的有效气压层补齐这些层。

#### 对气压积分

设置 `integration_level="pressure"`（默认）时使用。由静力平衡方程：

$$
dp = -\rho_m \thinspace g \thinspace dh \quad \Rightarrow \quad dh = -\frac{dp}{\rho_m \thinspace g}
$$

代入 ZTD 的积分公式，将积分变量由高度 $h$ 换为气压 $p$：

$$
\text{ZTD} = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g} \thinspace dp + \text{ZTD}_{top}
$$

气象参数只在气压层上已知，因此先计算每两个相邻气压层之间的延迟，再从顶层向下累加，得到第 $j$ 层的 ZTD。 $N_h$ 和 $N_w$ 随高度的变化规律不同，两部分的层间延迟分别计算：

$$
\text{ZTD}_j = \sum_{i=1}^{j-1} \left( \Delta \text{ZHD}_i + \Delta \text{ZWD}_i \right) + \text{ZTD}_{top}
$$

**静力学部分**： $N_h$ 与 $\rho_m$ 成正比，因此被积函数 $f$ 只随重力 $g$ 缓慢变化，第 $i$ 层与第 $i+1$ 层之间采用梯形积分：

$$
\Delta \text{ZHD}_i = \frac{f_i + f_{i+1}}{2} (p_{i+1} - p_i), \quad f = \frac{10^{-6} N_h}{\rho_m \thinspace g}
$$

**湿部分**：水汽压近似随气压按幂函数变化（Askne and Nordius, 1987），因此设 $y$ 在两层之间也是气压 $p$ 的幂函数，即 $\ln y$ 随 $\ln p$ 线性变化，积分得到：

$$
\Delta \text{ZWD}_i = \frac{y_{i+1} - y_i}{\ln (y_{i+1} / y_i)} \ln \frac{p_{i+1}}{p_i}, \quad y = \frac{10^{-6} N_w \thinspace p}{\rho_m \thinspace g}
$$

式中正高 $H$ 处的重力为：

$$
g = g(\varphi) \cdot \left(\frac{R(\varphi)}{R(\varphi) + H}\right)^2
$$

#### 对高度积分

设置 `integration_level="height"` 时使用。先将气象参数[重采样到等间距椭球高网格](#气象参数垂直插值和外推)，再用 Simpson 法对高度积分。

#### 顶层以上的延迟

顶层 ZTD 仅考虑静力学延迟 ZHD，采用 Davis 改进的 Saastamoinen 模型：

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

其中 $p$ 为气压（hPa）， $\varphi$ 为纬度（rad）， $h$ 为椭球高（m）。

### 对流层延迟垂直插值与外推

设置 `output_mode="point"`（默认）时，将 ZTD 垂直剖面插值或外推到给定高程。

**插值**（给定高程 $h_{site}$ 在相邻高度层之间， $h_{site} \ge h_{bottom}$）：

设 $h_i$ 和 $h_{i+1}$ 为 $h_{site}$ 上下相邻的高度层， $w = (h_{site} - h_i) / (h_{i+1} - h_i)$。

ZTD 随高度近似按指数变化，采用对数线性插值：

$$
\text{ZTD}(h_{site}) = \exp\left[ (1 - w) \ln \text{ZTD}_i + w \ln \text{ZTD}_{i+1} \right]
$$

**外推**（给定高程低于最低高度层 $h_{bottom}$）：

1. 按[气象参数垂直插值和外推](#气象参数垂直插值和外推)的方法将底层气象参数外推到给定高程，计算该处的折射率 $N_{site}$。
2. 梯形积分外推层的延迟增量：

$$
\Delta \text{ZTD} = 10^{-6} \cdot \frac{N_{bottom} + N_{site}}{2} \cdot (h_{bottom} - h_{site})
$$

$$
\text{ZTD}_{site} = \text{ZTD}_{bottom} + \Delta \text{ZTD}
$$

---

## 参考文献

- Aparicio, J. M. (2026). An update to the expression of atmospheric refractivity for GNSS signals. *Atmospheric Measurement Techniques*, 19, 5135-5155. https://doi.org/10.5194/amt-19-5135-2026
- Askne, J., & Nordius, H. (1987). Estimation of tropospheric delay for microwaves from surface weather data. *Radio Science*, 22(3), 379-386.
- Bevis, M., et al. (1994). GPS meteorology: Mapping zenith wet delays onto precipitable water. *Journal of Applied Meteorology*, 33(3), 379-386.
- Davis, J. L., et al. (1985). Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. *Radio Science*, 20(6), 1593-1607. https://doi.org/10.1029/RS020i006p01593
- ECMWF (2021). *IFS documentation CY47R3 -- Part IV: Physical processes*. Chapter 12.
- Healy, S. (2009). *Refractivity coefficients used in the assimilation of GPS radio occultation measurements*. GRAS SAF Report 09. https://rom-saf.eumetsat.int/general-documents/gsr/gsr_09.pdf
- Kleijer, F. (2004). *Troposphere modeling and filtering for precise GPS leveling*. Publications on Geodesy 56, Netherlands Geodetic Commission. https://doi.org/10.54419/qz77xn
- Mahoney, M. J. (2001). A discussion of various measures of altitude. *NASA Jet Propulsion Laboratory*.
- Owens, J. C. (1967). Optical refractive index of air: Dependence on pressure, temperature and composition. *Applied Optics*, 6(1), 51-59.
- Rueger, J. M. (2002). Refractive index formulae for radio waves. *Proceedings of the FIG XXII International Congress*. https://www.fig.net/resources/proceedings/fig_proceedings/fig_2002/Js28/JS28_rueger.pdf
- Turner, D. D., et al. (2003). Dry bias and variability in Vaisala RS80-H radiosondes: The ARM experience. *Journal of Atmospheric and Oceanic Technology*, 20(1), 117-132.
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
