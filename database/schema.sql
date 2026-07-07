IF DB_ID('TFG_Oncologia') IS NULL
BEGIN
    CREATE DATABASE TFG_Oncologia;
END
GO

USE TFG_Oncologia;
GO

IF OBJECT_ID('dbo.Highlight', 'U') IS NOT NULL DROP TABLE dbo.Highlight;
IF OBJECT_ID('dbo.Informe', 'U') IS NOT NULL DROP TABLE dbo.Informe;
IF OBJECT_ID('dbo.Consulta', 'U') IS NOT NULL DROP TABLE dbo.Consulta;
IF OBJECT_ID('dbo.Paciente', 'U') IS NOT NULL DROP TABLE dbo.Paciente;
IF OBJECT_ID('dbo.Medico', 'U') IS NOT NULL DROP TABLE dbo.Medico;
GO
/****** Object:  Table [dbo].[Consulta]    Script Date: 12/02/2026 18:15:32 ******/
SET ANSI_NULLS ON
GO
SET QUOTED_IDENTIFIER ON
GO
CREATE TABLE [dbo].[Consulta](
	[ConsultaId] [int] IDENTITY(1,1) NOT NULL,
	[MedicoId] [int] NOT NULL,
	[PacienteId] [int] NOT NULL,
	[FechaHoraInicio] [datetime2](0) NOT NULL,
	[TranscripcionDiarizadaJson] [nvarchar](max) NULL,
	[PipelineVersion] [nvarchar](50) NULL,
	[AudioConsulta] [varbinary](max) NULL,
	[AudioDescripcion] [varbinary](max) NULL,
	[AudioExploracionFisica] [varbinary](max) NULL,
	[AudioPlan] [varbinary](max) NULL,
	[AudioFormat] [nvarchar](20) NULL,
 CONSTRAINT [PK_Consulta] PRIMARY KEY CLUSTERED 
(
	[ConsultaId] ASC
)WITH (PAD_INDEX = OFF, STATISTICS_NORECOMPUTE = OFF, IGNORE_DUP_KEY = OFF, ALLOW_ROW_LOCKS = ON, ALLOW_PAGE_LOCKS = ON, OPTIMIZE_FOR_SEQUENTIAL_KEY = OFF) ON [PRIMARY]
) ON [PRIMARY] TEXTIMAGE_ON [PRIMARY]
GO
/****** Object:  Table [dbo].[Highlight]    Script Date: 12/02/2026 18:15:32 ******/
SET ANSI_NULLS ON
GO
SET QUOTED_IDENTIFIER ON
GO
CREATE TABLE [dbo].[Highlight](
	[HighlightId] [int] IDENTITY(1,1) NOT NULL,
	[ConsultaId] [int] NOT NULL,
	[StartMs] [int] NULL,
	[EndMs] [int] NULL,
	[Speaker] [nvarchar](50) NULL,
	[Texto] [nvarchar](max) NOT NULL,
	[CreatedAt] [datetime2](0) NOT NULL,
	[Score] [decimal](6, 4) NULL,
 CONSTRAINT [PK_Highlight] PRIMARY KEY CLUSTERED 
(
	[HighlightId] ASC
)WITH (PAD_INDEX = OFF, STATISTICS_NORECOMPUTE = OFF, IGNORE_DUP_KEY = OFF, ALLOW_ROW_LOCKS = ON, ALLOW_PAGE_LOCKS = ON, OPTIMIZE_FOR_SEQUENTIAL_KEY = OFF) ON [PRIMARY]
) ON [PRIMARY] TEXTIMAGE_ON [PRIMARY]
GO
/****** Object:  Table [dbo].[Informe]    Script Date: 12/02/2026 18:15:32 ******/
SET ANSI_NULLS ON
GO
SET QUOTED_IDENTIFIER ON
GO
CREATE TABLE [dbo].[Informe](
	[InformeId] [int] IDENTITY(1,1) NOT NULL,
	[ConsultaId] [int] NOT NULL,
	[VersionNum] [int] NOT NULL,
	[IsFinal] [bit] NOT NULL,
	[CreatedAt] [datetime2](0) NOT NULL,
	[CreatedByMedicoId] [int] NULL,
	[FullText] [nvarchar](max) NOT NULL,
	[Descripcion] [nvarchar](max) NOT NULL,
	[ExploracionFisica] [nvarchar](max) NOT NULL,
	[Medicacion] [nvarchar](max) NULL,
	[Toxicologia] [nvarchar](max) NULL,
	[OtrasExploraciones] [nvarchar](max) NULL,
	[OtrasValoraciones] [nvarchar](max) NULL,
	[Analitica] [nvarchar](max) NULL,
        [ResumenAutomatico] [nvarchar](max) NULL,
	[Plan] [nvarchar](max) NOT NULL,
 CONSTRAINT [PK_Informe] PRIMARY KEY CLUSTERED 
(
	[InformeId] ASC
)WITH (PAD_INDEX = OFF, STATISTICS_NORECOMPUTE = OFF, IGNORE_DUP_KEY = OFF, ALLOW_ROW_LOCKS = ON, ALLOW_PAGE_LOCKS = ON, OPTIMIZE_FOR_SEQUENTIAL_KEY = OFF) ON [PRIMARY],
 CONSTRAINT [UQ_Informe_Consulta_Version] UNIQUE NONCLUSTERED 
(
	[ConsultaId] ASC,
	[VersionNum] ASC
)WITH (PAD_INDEX = OFF, STATISTICS_NORECOMPUTE = OFF, IGNORE_DUP_KEY = OFF, ALLOW_ROW_LOCKS = ON, ALLOW_PAGE_LOCKS = ON, OPTIMIZE_FOR_SEQUENTIAL_KEY = OFF) ON [PRIMARY]
) ON [PRIMARY] TEXTIMAGE_ON [PRIMARY]
GO
/****** Object:  Table [dbo].[Medico]    Script Date: 12/02/2026 18:15:32 ******/
SET ANSI_NULLS ON
GO
SET QUOTED_IDENTIFIER ON
GO
CREATE TABLE [dbo].[Medico](
	[MedicoId] [int] IDENTITY(1,1) NOT NULL,
	[Nombre] [nvarchar](200) NULL,
 CONSTRAINT [PK_Medico] PRIMARY KEY CLUSTERED 
(
	[MedicoId] ASC
)WITH (PAD_INDEX = OFF, STATISTICS_NORECOMPUTE = OFF, IGNORE_DUP_KEY = OFF, ALLOW_ROW_LOCKS = ON, ALLOW_PAGE_LOCKS = ON, OPTIMIZE_FOR_SEQUENTIAL_KEY = OFF) ON [PRIMARY]
) ON [PRIMARY]
GO
/****** Object:  Table [dbo].[Paciente]    Script Date: 12/02/2026 18:15:32 ******/
SET ANSI_NULLS ON
GO
SET QUOTED_IDENTIFIER ON
GO
CREATE TABLE [dbo].[Paciente](
	[PacienteId] [int] IDENTITY(1,1) NOT NULL,
	[CodigoPseudo] [nvarchar](100) NOT NULL,
 CONSTRAINT [PK_Paciente] PRIMARY KEY CLUSTERED 
(
	[PacienteId] ASC
)WITH (PAD_INDEX = OFF, STATISTICS_NORECOMPUTE = OFF, IGNORE_DUP_KEY = OFF, ALLOW_ROW_LOCKS = ON, ALLOW_PAGE_LOCKS = ON, OPTIMIZE_FOR_SEQUENTIAL_KEY = OFF) ON [PRIMARY],
 CONSTRAINT [UQ_Paciente_CodigoPseudo] UNIQUE NONCLUSTERED 
(
	[CodigoPseudo] ASC
)WITH (PAD_INDEX = OFF, STATISTICS_NORECOMPUTE = OFF, IGNORE_DUP_KEY = OFF, ALLOW_ROW_LOCKS = ON, ALLOW_PAGE_LOCKS = ON, OPTIMIZE_FOR_SEQUENTIAL_KEY = OFF) ON [PRIMARY]
) ON [PRIMARY]
GO
ALTER TABLE [dbo].[Highlight] ADD  CONSTRAINT [DF_Highlight_CreatedAt]  DEFAULT (sysutcdatetime()) FOR [CreatedAt]
GO
ALTER TABLE [dbo].[Informe] ADD  CONSTRAINT [DF_Informe_IsFinal]  DEFAULT ((0)) FOR [IsFinal]
GO
ALTER TABLE [dbo].[Informe] ADD  CONSTRAINT [DF_Informe_CreatedAt]  DEFAULT (sysutcdatetime()) FOR [CreatedAt]
GO
ALTER TABLE [dbo].[Consulta]  WITH CHECK ADD  CONSTRAINT [FK_Consulta_Medico] FOREIGN KEY([MedicoId])
REFERENCES [dbo].[Medico] ([MedicoId])
GO
ALTER TABLE [dbo].[Consulta] CHECK CONSTRAINT [FK_Consulta_Medico]
GO
ALTER TABLE [dbo].[Consulta]  WITH CHECK ADD  CONSTRAINT [FK_Consulta_Paciente] FOREIGN KEY([PacienteId])
REFERENCES [dbo].[Paciente] ([PacienteId])
GO
ALTER TABLE [dbo].[Consulta] CHECK CONSTRAINT [FK_Consulta_Paciente]
GO
ALTER TABLE [dbo].[Highlight]  WITH CHECK ADD  CONSTRAINT [FK_Highlight_Consulta] FOREIGN KEY([ConsultaId])
REFERENCES [dbo].[Consulta] ([ConsultaId])
GO
ALTER TABLE [dbo].[Highlight] CHECK CONSTRAINT [FK_Highlight_Consulta]
GO
ALTER TABLE [dbo].[Informe]  WITH CHECK ADD  CONSTRAINT [FK_Informe_Consulta] FOREIGN KEY([ConsultaId])
REFERENCES [dbo].[Consulta] ([ConsultaId])
GO
ALTER TABLE [dbo].[Informe] CHECK CONSTRAINT [FK_Informe_Consulta]
GO
ALTER TABLE [dbo].[Informe]  WITH CHECK ADD  CONSTRAINT [FK_Informe_Medico] FOREIGN KEY([CreatedByMedicoId])
REFERENCES [dbo].[Medico] ([MedicoId])
GO
ALTER TABLE [dbo].[Informe] CHECK CONSTRAINT [FK_Informe_Medico]
GO
