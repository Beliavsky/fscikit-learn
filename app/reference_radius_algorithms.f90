program reference_radius_algorithms
 use sklearn_common,only:dp
 use sklearn_neighbors,only:radius_neighbors_classifier,radius_neighbors_regressor,neighbor_probability
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_distance_metrics,only:get_metric
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(radius_neighbors_classifier)::c,empty_c
 type(radius_neighbors_regressor)::r,empty_r
 type(neighbor_metric_parameters)::params
 type(neighbor_probability),allocatable::prob(:)
 type(csr_matrix)::sx,sq,graph
 real(dp),allocatable::x(:,:),q(:,:),yr(:,:),prediction(:,:),distances(:,:),flat(:)
 integer,allocatable::yc(:,:),indices(:,:),labels(:,:),classes(:),sizes(:)
 integer::task,t,n,p,m,storage,query,k,leaf,status,i,j,method,first,last
 real(dp)::power,remaining_p,radius
 character(16)::metric,algorithm,weights,variant,kernel
 do
  read(*,*,iostat=status)task,t,n,p,m,storage,query,k,leaf,power,radius,metric,variant,algorithm,weights
  if(status/=0)exit
  allocate(x(n,p),q(m,p),yr(n,t),yc(n,t))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  do i=1,n;read(*,*)yr(i,:);end do
  do i=1,n;read(*,*)yc(i,:);end do
  sx=csr_from_dense(x,store_zeros=metric=='precomputed');sq=csr_from_dense(q,store_zeros=metric=='precomputed')
  c=empty_c;r=empty_r;params=neighbor_metric_parameters();kernel=metric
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
  c%metric=metric;c%algorithm=algorithm;c%leaf_size=leaf;c%radius=radius;c%weights=weights;c%p=power
  r%metric=metric;r%algorithm=algorithm;r%leaf_size=leaf;r%radius=radius;r%weights=weights;r%p=power
  if(index(variant,'object_')==1)then
   c%metric_object=params%kernel(kernel,power);r%metric_object=params%kernel(kernel,power)
  else
   c%metric_params=params;r%metric_params=params
  end if
  c%outlier_mode='most_frequent'
  if(k==0)c%outlier_mode='error'
  if(k==2)then
   c%outlier_mode='label';c%outlier_label=5
   if(t==2)c%outlier_labels=[5,3]
  end if
  if(task==0)then
   if(storage==0)then
    call c%fit(x,yc)
   else
    call c%fit(sx,yc)
   end if
   if(query==0)then
    graph=c%radius_neighbors_graph(q,mode='distance',sort_results=.true.);labels=c%predict_matrix_mutable(q);prob=c%predict_proba_multioutput_mutable(q)
   else if(query==1)then
    graph=c%radius_neighbors_graph(sq,mode='distance',sort_results=.true.);labels=c%predict_matrix_mutable(sq);prob=c%predict_proba_multioutput_mutable(sq)
   else
    graph=c%radius_neighbors_graph(mode='distance',sort_results=.true.);labels=c%predict_matrix_mutable();prob=c%predict_proba_multioutput_mutable()
   end if
   prediction=real(labels,dp);sizes=[(size(prob(j)%classes),j=1,t)]
   allocate(classes(sum(sizes)),flat(size(prediction,1)*sum(sizes)));first=1;last=0
   do j=1,t
    classes(first:first+sizes(j)-1)=prob(j)%classes
    flat(last+1:last+size(prob(j)%values))=reshape(transpose(prob(j)%values),[size(prob(j)%values)])
    first=first+sizes(j);last=last+size(prob(j)%values)
   end do
   method=method_code(c%fit_method_)
  else
   if(storage==0)then
    if(t==1)then;call r%fit(x,yr(:,1));else;call r%fit(x,yr);end if
   else
    if(t==1)then;call r%fit(sx,yr(:,1));else;call r%fit(sx,yr);end if
   end if
   if(query==0)then
    graph=r%radius_neighbors_graph(q,mode='distance',sort_results=.true.);prediction=r%predict_matrix(q)
   else if(query==1)then
    graph=r%radius_neighbors_graph(sq,mode='distance',sort_results=.true.);prediction=r%predict_matrix(sq)
   else
    graph=r%radius_neighbors_graph(mode='distance',sort_results=.true.);prediction=r%predict_matrix()
   end if
   allocate(classes(0),sizes(0),flat(0));method=method_code(r%fit_method_)
  end if
  remaining_p=0
  if(task==0)then
   if(allocated(c%metric_params%p))remaining_p=c%metric_params%p
  else
   if(allocated(r%metric_params%p))remaining_p=r%metric_params%p
  end if
  write(*,'(6(i0,1x),es26.17e3)')method,p,n,size(prediction,1),t,leaf,remaining_p
  write(*,'(*(i0,1x))')graph%indptr
  write(*,'(*(i0,1x))')graph%indices
  write(*,'(*(es26.17e3,1x))')graph%data
  write(*,'(*(es26.17e3,1x))')transpose(prediction)
  write(*,'(*(i0,1x))')sizes
  write(*,'(*(i0,1x))')classes
  write(*,'(*(es26.17e3,1x))')flat
  deallocate(x,q,yr,yc,prediction,classes,sizes,flat)
  if(allocated(labels))deallocate(labels)
  if(allocated(prob))deallocate(prob)
 end do
contains
 integer function method_code(name)result(code)
  character(*),intent(in)::name
  code=0;if(name=='kd_tree')code=1
  if(name=='ball_tree')code=2
 end function
end program
