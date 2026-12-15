program reference_lof_metrics
 use sklearn_common,only:dp
 use sklearn_outlier,only:local_outlier_factor
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(local_outlier_factor)::model,empty
 type(neighbor_metric_parameters)::params
 type(csr_matrix)::sx,sq,g
 real(dp),allocatable::x(:,:),q(:,:),d(:,:),scores(:),decision(:)
 integer,allocatable::ids(:,:),training_labels(:),prediction(:),implicit(:)
 integer::n,p,m,storage,query,k,probe,leaf,novelty,status,i,j,method,nquery
 real(dp)::power,contamination
 character(16)::metric,variant,algorithm,kernel
 do
  read(*,*,iostat=status)n,p,m,storage,query,k,probe,leaf,novelty,power,contamination,metric,variant,algorithm
  if(status/=0)exit
  allocate(x(n,p),q(m,p))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  sx=csr_from_dense(x,store_zeros=metric=='precomputed');sq=csr_from_dense(q,store_zeros=metric=='precomputed')
  model=empty;params=neighbor_metric_parameters();kernel=metric
  select case(trim(variant))
  case('p3');params%p=3
  case('weighted');params%p=3;params%w=[(1._dp+.25_dp*j,j=1,p)]
  case('p_half');params%p=.5_dp
  case('variance','object_variance');params%v=[(1._dp+.25_dp*j,j=1,p)]
  case('precision','object_precision')
   allocate(params%vi(p,p));params%vi=0
   do j=1,p;params%vi(j,j)=1/(1._dp+.25_dp*j);end do
   if(p>1)then;params%vi(1,2)=.02_dp;params%vi(2,1)=.02_dp;end if
  case('object_override');kernel='euclidean'
  end select
  model%metric=metric;model%algorithm=algorithm;model%leaf_size=leaf;model%n_neighbors=k
  model%p=power;model%novelty=novelty==1;model%contamination=contamination
  if(index(variant,'object_')==1)then;model%metric_object=params%kernel(kernel,power)
  else;model%metric_params=params;end if
  if(novelty==0)then
   if(storage==0)then;training_labels=model%fit_predict(x);else;training_labels=model%fit_predict(sx);end if
  else
   if(storage==0)then;call model%fit(x);else;call model%fit(sx);end if
   training_labels=model%predict_mutable()
  end if
  if(probe<0)probe=model%n_neighbors_
  if(probe==0)then
   if(query==0)then
    call model%kneighbors_mutable(q,d,ids);g=model%kneighbors_graph_mutable(q,mode='distance')
   else if(query==1)then
    call model%kneighbors_mutable(sq,d,ids);g=model%kneighbors_graph_mutable(sq,mode='distance')
   else
    call model%kneighbors_mutable(distances=d,indices=ids);g=model%kneighbors_graph_mutable(mode='distance')
   end if
   probe=model%n_neighbors
  else
   if(query==0)then
    call model%kneighbors_mutable(q,d,ids,probe);g=model%kneighbors_graph_mutable(q,probe,'distance')
   else if(query==1)then
    call model%kneighbors_mutable(sq,d,ids,probe);g=model%kneighbors_graph_mutable(sq,probe,'distance')
   else
    call model%kneighbors_mutable(distances=d,indices=ids,n_neighbors=probe);g=model%kneighbors_graph_mutable(n_neighbors=probe,mode='distance')
   end if
  end if
  if(novelty==1)then
   if(query==0)then
    scores=model%score_samples_mutable(q);decision=model%decision_function_mutable(q);prediction=model%predict_mutable(q)
   else if(query==1)then
    scores=model%score_samples_mutable(sq);decision=model%decision_function_mutable(sq);prediction=model%predict_mutable(sq)
   else if(storage==0)then
    scores=model%score_samples_mutable(x);decision=model%decision_function_mutable(x);prediction=model%predict_mutable(x)
   else
    scores=model%score_samples_mutable(sx);decision=model%decision_function_mutable(sx);prediction=model%predict_mutable(sx)
   end if
   implicit=model%predict_mutable()
  else
   allocate(scores(0),decision(0),prediction(0),implicit(0))
  end if
  method=0;if(model%fit_method_=='kd_tree')method=1
  if(model%fit_method_=='ball_tree')method=2
  nquery=size(d,1)
  write(*,'(*(i0,1x))')method,n,p,model%n_neighbors_,probe,nquery
  write(*,'(es26.17e3)')model%offset_
  write(*,'(*(es26.17e3,1x))')model%negative_outlier_factor_
  write(*,'(*(es26.17e3,1x))')model%lrd_
  write(*,'(*(es26.17e3,1x))')transpose(model%distances_fit_X_)
  write(*,'(*(i0,1x))')training_labels
  write(*,'(*(es26.17e3,1x))')transpose(d)
  write(*,'(*(i0,1x))')transpose(ids)
  write(*,'(*(i0,1x))')g%indptr
  write(*,'(*(i0,1x))')g%indices
  write(*,'(*(es26.17e3,1x))')g%data
  write(*,'(*(es26.17e3,1x))')scores
  write(*,'(*(es26.17e3,1x))')decision
  write(*,'(*(i0,1x))')prediction
  write(*,'(*(i0,1x))')implicit
  deallocate(x,q,d,ids,scores,decision,training_labels,prediction,implicit)
 end do
end program
