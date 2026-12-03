program reference_sparse_lof_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_outlier,only:local_outlier_factor
  implicit none
  type(local_outlier_factor)::model
  type(csr_matrix)::x,q
  real(dp),allocatable::xd(:,:),qd(:,:),values(:)
  integer,allocatable::labels(:),ptr(:),col(:)
  integer::n,p,m,nz,nq,k,sfit,squery,nov,ios
  real(dp)::power,contamination
  character(16)::metric,algorithm
  do
    read(*,*,iostat=ios)n,p,m,nz,nq,k,sfit,squery,nov,power,contamination,metric,algorithm
    if(ios<0)exit
    if(ios/=0)error stop 'invalid LOF header'
    allocate(ptr(n+1),col(nz),values(nz))
    read(*,*)ptr;read(*,*)col;read(*,*)values
    x=csr_from_arrays(n,p,ptr,col,values);deallocate(ptr,col,values)
    allocate(ptr(m+1),col(nq),values(nq))
    read(*,*)ptr;read(*,*)col;read(*,*)values
    q=csr_from_arrays(m,p,ptr,col,values);deallocate(ptr,col,values)
    model%n_neighbors=k;model%p=power;model%contamination=contamination
    model%metric=metric;model%algorithm=algorithm;model%novelty=nov==1
    if(sfit==0)then
      xd=x%to_dense()
      if(model%novelty)then
        call model%fit(xd)
      else
        labels=model%fit_predict(xd)
      end if
    else
      if(model%novelty)then
        call model%fit(x)
      else
        labels=model%fit_predict(x)
      end if
    end if
    write(*,'(*(i0,1x))')model%n_neighbors_,model%n_features_in_,model%n_samples_fit_
    write(*,'(*(es25.17e3,1x))')model%negative_outlier_factor_
    write(*,'(*(es25.17e3,1x))')model%lrd_
    write(*,'(*(es25.17e3,1x))')model%k_distance_
    write(*,'(es25.17e3)')model%offset_
    if(model%novelty)then
      labels=model%predict()
      write(*,'(*(i0,1x))')labels
      if(squery==0)then
        qd=q%to_dense()
        write(*,'(*(es25.17e3,1x))')model%score_samples(qd)
        write(*,'(*(es25.17e3,1x))')model%decision_function(qd)
        write(*,'(*(i0,1x))')model%predict(qd)
      else
        write(*,'(*(es25.17e3,1x))')model%score_samples(q)
        write(*,'(*(es25.17e3,1x))')model%decision_function(q)
        write(*,'(*(i0,1x))')model%predict(q)
      end if
    else
      write(*,'(*(i0,1x))')labels
    end if
  end do
end program
