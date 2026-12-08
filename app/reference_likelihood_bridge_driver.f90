program reference_likelihood_bridge_driver
 use sklearn_common,only:dp
 use sklearn_decomposition,only:pca,factor_analysis,latent_dirichlet_allocation
 use sklearn_pipeline,only:pipeline
 use sklearn_frozen,only:frozen_estimator
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 class(*),allocatable,target::base
 class(*),allocatable::graph
 type(pipeline)::chain,outer
 type(frozen_estimator)::frozen
 type(standard_scaler)::scale
 type(csr_matrix)::sparse
 real(dp)::x(24,4),q(3,4),value
 real(dp),allocatable::samples(:)
 integer::kind,layout,storage,labels
 character(12)::arg
 call get_command_argument(1,arg);read(arg,*)kind
 call get_command_argument(2,arg);read(arg,*)layout
 call get_command_argument(3,arg);read(arg,*)storage
 call get_command_argument(4,arg);read(arg,*)labels
 read(*,*)x;read(*,*)q;sparse=csr_from_dense(q)
 select case(kind)
 case(0)
  block
   type(pca)::model
   model%n_components=2;allocate(base,source=model)
  end block
 case(1)
  block
   type(factor_analysis)::model
   model%n_components=2;model%max_iter=4;allocate(base,source=model)
  end block
 case(2)
  block
   type(latent_dirichlet_allocation)::model
   model%n_components=2;model%max_iter=4;model%batch_size=7;model%max_doc_update_iter=15;allocate(base,source=model)
  end block
 end select
 if(layout<2)then
  allocate(chain%steps(2));chain%steps(1)%name='scale';scale%with_mean=.false.
  allocate(chain%steps(1)%model,source=scale);chain%steps(2)%name='reduce';allocate(chain%steps(2)%model,source=base)
  if(layout==0)then
   allocate(graph,source=chain)
  else
   allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=chain)
   allocate(graph,source=outer)
  end if
  select type(graph)
  type is(pipeline);call graph%fit(x)
  end select
 else
  select type(base)
  type is(pca);call base%fit(x)
  type is(factor_analysis);call base%fit(x)
  type is(latent_dirichlet_allocation);call base%fit(x)
  end select
  call frozen%set_params(base)
  if(layout==2)then
   allocate(graph,source=frozen)
  else
   allocate(chain%steps(1));chain%steps(1)%name='frozen';allocate(chain%steps(1)%model,source=frozen)
   call chain%fit(x);allocate(graph,source=chain)
  end if
 end if
 select type(graph)
 type is(pipeline)
  if(storage==0)then
   select case(labels)
   case(0);value=graph%score(q)
   case(1);value=graph%score(q,[0._dp,1._dp])
   case(2);value=graph%score(q,[0,1])
   case(3);value=graph%score(q,reshape([0._dp,1._dp,1._dp,0._dp],[2,2]))
   case(4);value=graph%score(q,reshape([0,1,1,0],[2,2]))
   end select
   if(kind<2)samples=graph%score_samples(q)
  else
   select case(labels)
   case(0);value=graph%score(sparse)
   case(1);value=graph%score(sparse,[0._dp,1._dp])
   case(2);value=graph%score(sparse,[0,1])
   case(3);value=graph%score(sparse,reshape([0._dp,1._dp,1._dp,0._dp],[2,2]))
   case(4);value=graph%score(sparse,reshape([0,1,1,0],[2,2]))
   end select
   if(kind<2)samples=graph%score_samples(sparse)
  end if
 type is(frozen_estimator)
  if(storage==0)then
   select case(labels)
   case(0);value=graph%score(q)
   case(1);value=graph%score(q,[0._dp,1._dp])
   case(2);value=graph%score(q,[0,1])
   case(3);value=graph%score(q,reshape([0._dp,1._dp,1._dp,0._dp],[2,2]))
   case(4);value=graph%score(q,reshape([0,1,1,0],[2,2]))
   end select
   if(kind<2)samples=graph%score_samples(q)
  else
   select case(labels)
   case(0);value=graph%score(sparse)
   case(1);value=graph%score(sparse,[0._dp,1._dp])
   case(2);value=graph%score(sparse,[0,1])
   case(3);value=graph%score(sparse,reshape([0._dp,1._dp,1._dp,0._dp],[2,2]))
   case(4);value=graph%score(sparse,reshape([0,1,1,0],[2,2]))
   end select
   if(kind<2)samples=graph%score_samples(sparse)
  end if
 end select
 print *,value
 if(allocated(samples))then
  print *,samples
 else
  print *
 end if
end program
